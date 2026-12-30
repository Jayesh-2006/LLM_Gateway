"""Administrator web dashboard routes served directly by FastAPI."""

import asyncio
import hashlib
import hmac
import ipaddress
import json
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from asyncpg import InterfaceError, PostgresError
from fastapi import APIRouter, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict, StrictInt, ValidationError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from .admin import (
    AdminError,
    create_client,
    format_usd,
    issue_api_key,
    list_api_keys,
    list_clients,
    parse_budget_picousd,
    parse_client_name,
    parse_period,
    revoke_api_key,
    set_client_budget,
)
from .config import Settings
from .contracts import ApiError, ErrorResponse
from .storage.accounting import current_budget_period, empty_usage_totals, usage_totals_by_client
from .storage.models import (
    DEFAULT_RATE_LIMIT_BURST,
    DEFAULT_RATE_LIMIT_RPM,
    MAX_RATE_LIMIT_BURST,
    MAX_RATE_LIMIT_RPM,
)

STATIC_DIR = Path(__file__).resolve().parent / "admin_static"
SESSION_COOKIE_NAME = "llm_gateway_admin_session"
_SESSION_TTL_SECONDS = 8 * 60 * 60
_MAX_SESSIONS = 64
_LOGIN_WINDOW_SECONDS = 5 * 60
_MAX_LOGIN_FAILURES = 10
_MAX_LOGIN_TRACKED_IPS = 256
_MAX_JSON_BODY_BYTES = 16_384
_MAX_RECORD_ID = 2_147_483_647
_DATABASE_TIMEOUT_SECONDS = 5.0
_SECURITY_HEADERS = {
    "Cache-Control": "no-store",
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
        "connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
    ),
}


@dataclass(frozen=True)
class _AdminSession:
    csrf_token: str
    expires_at: float


class AdminSessionStore:
    """In-memory hashed session store and login throttle for single-worker admin access."""

    def __init__(self) -> None:
        self._sessions: dict[str, _AdminSession] = {}
        self._login_failures: dict[str, list[float]] = {}

    @staticmethod
    def _digest(token: str) -> str:
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def _prune_sessions(self, now: float) -> None:
        expired = [key for key, item in self._sessions.items() if item.expires_at <= now]
        for key in expired:
            del self._sessions[key]

    def create(self) -> tuple[str, _AdminSession]:
        now = time.monotonic()
        self._prune_sessions(now)
        if len(self._sessions) >= _MAX_SESSIONS:
            oldest = min(self._sessions, key=lambda key: self._sessions[key].expires_at)
            del self._sessions[oldest]
        raw_token = secrets.token_urlsafe(32)
        session = _AdminSession(csrf_token=secrets.token_urlsafe(32), expires_at=now + _SESSION_TTL_SECONDS)
        self._sessions[self._digest(raw_token)] = session
        return raw_token, session

    def get(self, raw_token: str | None) -> _AdminSession | None:
        if not raw_token or len(raw_token) > 256:
            return None
        now = time.monotonic()
        key = self._digest(raw_token)
        session = self._sessions.get(key)
        if session is None:
            return None
        if session.expires_at <= now:
            del self._sessions[key]
            return None
        return session

    def delete(self, raw_token: str | None) -> None:
        if raw_token and len(raw_token) <= 256:
            self._sessions.pop(self._digest(raw_token), None)

    def _prune_failures(self, ip: str, now: float) -> list[float]:
        cutoff = now - _LOGIN_WINDOW_SECONDS
        recent = [ts for ts in self._login_failures.get(ip, ()) if ts > cutoff]
        if recent:
            self._login_failures[ip] = recent
        else:
            self._login_failures.pop(ip, None)
        return recent

    def retry_after(self, ip: str) -> int | None:
        now = time.monotonic()
        recent = self._prune_failures(ip, now)
        if len(recent) < _MAX_LOGIN_FAILURES:
            return None
        remaining = int(_LOGIN_WINDOW_SECONDS - (now - recent[0])) + 1
        return max(1, remaining)

    def record_failure(self, ip: str) -> None:
        now = time.monotonic()
        if ip not in self._login_failures and len(self._login_failures) >= _MAX_LOGIN_TRACKED_IPS:
            cutoff = now - _LOGIN_WINDOW_SECONDS
            stale = [key for key, times in self._login_failures.items() if not times or times[-1] <= cutoff]
            for key in stale:
                del self._login_failures[key]
            if len(self._login_failures) >= _MAX_LOGIN_TRACKED_IPS:
                oldest = min(self._login_failures, key=lambda key: self._login_failures[key][0])
                del self._login_failures[oldest]
        recent = self._prune_failures(ip, now)
        recent.append(now)
        self._login_failures[ip] = recent

    def clear_failures(self, ip: str) -> None:
        self._login_failures.pop(ip, None)


class _CreateClientBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    rpm: StrictInt = DEFAULT_RATE_LIMIT_RPM
    burst: StrictInt = DEFAULT_RATE_LIMIT_BURST
    monthly_usd: str | None = None


class _UpdateBudgetBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    monthly_usd: str | None


def _apply_headers(response: Response) -> Response:
    for header, value in _SECURITY_HEADERS.items():
        response.headers[header] = value
    return response


def _json_response(request: Request, payload: dict, *, status_code: int = 200) -> JSONResponse:
    response = JSONResponse(payload, status_code=status_code)
    request_id = getattr(request.state, "request_id", None)
    if request_id:
        response.headers["X-Request-ID"] = request_id
    return _apply_headers(response)


def _error(
    request: Request, status: int, code: str, message: str, *, retry_after: int | None = None
) -> JSONResponse:
    error_type: Literal["invalid_request_error", "rate_limit_error", "api_error"] = "api_error"
    if status in (400, 403, 404, 413):
        error_type = "invalid_request_error"
    elif status == 429:
        error_type = "rate_limit_error"
    body = ErrorResponse(error=ApiError(type=error_type, code=code, message=message))
    response = _json_response(request, body.model_dump(), status_code=status)
    if retry_after is not None:
        response.headers["Retry-After"] = str(retry_after)
    return response


def _secret_equals(provided: str, expected: str) -> bool:
    return hmac.compare_digest(
        hashlib.sha256(provided.encode("utf-8")).digest(),
        hashlib.sha256(expected.encode("utf-8")).digest(),
    )


def _is_loopback_ip(host: str) -> bool:
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if address.is_loopback:
        return True
    return isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None and address.ipv4_mapped.is_loopback


def _is_local_host_header(request: Request) -> bool:
    hosts = request.headers.getlist("host")
    if len(hosts) != 1 or not hosts[0]:
        return False
    try:
        parsed = urlsplit(f"http://{hosts[0]}")
        _ = parsed.port
    except ValueError:
        return False
    if (
        not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path
        or parsed.query
        or parsed.fragment
    ):
        return False
    return parsed.hostname.lower() == "localhost" or _is_loopback_ip(parsed.hostname)


def _check_access(request: Request, settings: Settings) -> JSONResponse | None:
    if settings.admin_allow_remote:
        return None
    client_host = request.client.host if request.client is not None else ""
    if not _is_loopback_ip(client_host) or not _is_local_host_header(request):
        return _error(request, 403, "admin_forbidden", "Admin access is restricted to local requests.")
    return None


def _check_same_origin(request: Request, settings: Settings) -> JSONResponse | None:
    fetch_sites = request.headers.getlist("sec-fetch-site")
    if any(value.lower() not in {"same-origin", "none"} for value in fetch_sites):
        return _error(request, 403, "cross_site_blocked", "Cross-site administrative requests are blocked.")
    origins = request.headers.getlist("origin")
    if not origins:
        return None
    hosts = request.headers.getlist("host")
    if len(origins) != 1 or len(hosts) != 1:
        return _error(request, 403, "cross_site_blocked", "Cross-site administrative requests are blocked.")
    try:
        parsed = urlsplit(origins[0])
    except ValueError:
        return _error(request, 403, "cross_site_blocked", "Cross-site administrative requests are blocked.")
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.path not in {"", "/"}
        or parsed.query
        or parsed.fragment
        or parsed.netloc.lower() != hosts[0].lower()
        or (not settings.admin_allow_remote and parsed.scheme != request.url.scheme)
    ):
        return _error(request, 403, "cross_site_blocked", "Cross-site administrative requests are blocked.")
    return None


def _configured_token(settings: Settings) -> str | None:
    return settings.admin_token.get_secret_value() if settings.admin_token is not None else None


def _cookie_secure(request: Request, settings: Settings) -> bool:
    return settings.admin_cookie_secure or request.url.scheme == "https"


def _store(request: Request) -> AdminSessionStore:
    store = getattr(request.app.state, "admin_sessions", None)
    if store is None:
        store = AdminSessionStore()
        request.app.state.admin_sessions = store
    return store


def _require_admin(
    request: Request, settings: Settings, *, require_csrf: bool = False
) -> tuple[_AdminSession | None, JSONResponse | None]:
    blocked = _check_access(request, settings)
    if blocked is not None:
        return None, blocked
    if _configured_token(settings) is None:
        return None, _error(request, 503, "admin_disabled", "Admin dashboard is not configured.")
    if require_csrf:
        cross_site = _check_same_origin(request, settings)
        if cross_site is not None:
            return None, cross_site
    session = _store(request).get(request.cookies.get(SESSION_COOKIE_NAME))
    if session is None:
        return None, _error(request, 401, "admin_unauthorized", "Administrator authentication is required.")
    if require_csrf:
        csrf_headers = request.headers.getlist("x-csrf-token")
        if len(csrf_headers) != 1 or not _secret_equals(csrf_headers[0], session.csrf_token):
            return None, _error(request, 403, "invalid_csrf_token", "A valid CSRF token is required.")
    return session, None


async def _read_json_object(request: Request) -> dict | JSONResponse:
    content_type = request.headers.get("content-type", "")
    if content_type.split(";", 1)[0].strip().lower() != "application/json":
        return _error(request, 400, "invalid_request", "Expected a JSON request body.")
    raw_length = request.headers.get("content-length")
    if raw_length is not None:
        try:
            if int(raw_length) > _MAX_JSON_BODY_BYTES:
                return _error(request, 413, "request_too_large", "Request body exceeds 16 KiB.")
        except ValueError:
            return _error(request, 400, "invalid_request", "Invalid Content-Length header.")
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > _MAX_JSON_BODY_BYTES:
            return _error(request, 413, "request_too_large", "Request body exceeds 16 KiB.")
        body.extend(chunk)
    try:
        parsed = json.loads(bytes(body))
    except ValueError:
        return _error(request, 400, "invalid_request", "Request body must be valid JSON.")
    if not isinstance(parsed, dict):
        return _error(request, 400, "invalid_request", "Request body must be a JSON object.")
    return parsed


def _parse_id(value: int) -> int | None:
    return value if 1 <= value <= _MAX_RECORD_ID else None


def _format_signed_usd(picousd: int) -> str:
    return f"-{format_usd(-picousd)}" if picousd < 0 else format_usd(picousd)


def _format_totals(totals: dict[str, int]) -> dict:
    committed = totals["recorded_cost_picousd"] + totals["reconciled_cost_picousd"]
    return {
        "attempts": totals["attempts"],
        "input_tokens": totals["input_tokens"],
        "output_tokens": totals["output_tokens"],
        "total_tokens": totals["total_tokens"],
        "pending_attempts": totals["pending_attempts"],
        "unresolved_attempts": totals["unresolved_attempts"],
        "unbounded_attempts": totals["unbounded_attempts"],
        "recorded_cost_picousd": str(totals["recorded_cost_picousd"]),
        "recorded_cost_usd": format_usd(totals["recorded_cost_picousd"]),
        "reconciled_cost_picousd": str(totals["reconciled_cost_picousd"]),
        "reconciled_cost_usd": format_usd(totals["reconciled_cost_picousd"]),
        "committed_cost_picousd": str(committed),
        "committed_cost_usd": format_usd(committed),
        "reserved_picousd": str(totals["reserved_picousd"]),
        "reserved_usd": format_usd(totals["reserved_picousd"]),
    }


def _format_client_budget(client_budget: int | None, totals: dict[str, int]) -> dict:
    if client_budget is None:
        return {
            "monthly_budget_picousd": None,
            "monthly_budget_usd": None,
            "remaining_picousd": None,
            "remaining_usd": None,
            "over_budget": False,
        }
    if totals["unbounded_attempts"]:
        return {
            "monthly_budget_picousd": str(client_budget),
            "monthly_budget_usd": format_usd(client_budget),
            "remaining_picousd": None,
            "remaining_usd": None,
            "over_budget": False,
        }
    committed = totals["recorded_cost_picousd"] + totals["reconciled_cost_picousd"]
    remaining = client_budget - committed - totals["reserved_picousd"]
    return {
        "monthly_budget_picousd": str(client_budget),
        "monthly_budget_usd": format_usd(client_budget),
        "remaining_picousd": str(remaining),
        "remaining_usd": _format_signed_usd(remaining),
        "over_budget": remaining < 0,
    }


@asynccontextmanager
async def _db_session(request: Request, *, snapshot_readonly: bool = False) -> AsyncIterator[AsyncSession]:
    sessions = getattr(request.app.state, "sessions", None)
    if sessions is None:
        raise RuntimeError("admin_unavailable")
    try:
        async with asyncio.timeout(_DATABASE_TIMEOUT_SECONDS), sessions.begin() as session:
            if snapshot_readonly:
                await session.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY"))
            yield session
    except (InterfaceError, OSError, PostgresError, SQLAlchemyError, TimeoutError):
        raise RuntimeError("admin_unavailable") from None


def _static_file(request: Request, settings: Settings, filename: str, media_type: str) -> Response:
    blocked = _check_access(request, settings)
    if blocked is not None:
        return blocked
    return _apply_headers(FileResponse(STATIC_DIR / filename, media_type=media_type))


def build_admin_router(settings: Settings) -> APIRouter:
    router = APIRouter(prefix="/admin", include_in_schema=False)

    @router.get("")
    @router.get("/")
    async def admin_index(request: Request) -> Response:
        return _static_file(request, settings, "index.html", "text/html; charset=utf-8")

    @router.get("/assets/app.css")
    async def admin_css(request: Request) -> Response:
        return _static_file(request, settings, "app.css", "text/css; charset=utf-8")

    @router.get("/assets/app.js")
    async def admin_js(request: Request) -> Response:
        return _static_file(request, settings, "app.js", "application/javascript; charset=utf-8")

    @router.get("/api/session")
    async def admin_session(request: Request) -> JSONResponse:
        blocked = _check_access(request, settings)
        if blocked is not None:
            return blocked
        configured = _configured_token(settings) is not None
        if not configured:
            return _json_response(request, {"configured": False, "authenticated": False, "csrf_token": None})
        session = _store(request).get(request.cookies.get(SESSION_COOKIE_NAME))
        if session is None:
            return _json_response(request, {"configured": True, "authenticated": False, "csrf_token": None})
        return _json_response(
            request, {"configured": True, "authenticated": True, "csrf_token": session.csrf_token}
        )

    @router.post("/api/login")
    async def admin_login(request: Request) -> JSONResponse:
        blocked = _check_access(request, settings)
        if blocked is not None:
            return blocked
        expected = _configured_token(settings)
        if expected is None:
            return _error(request, 503, "admin_disabled", "Admin dashboard is not configured.")
        cross_site = _check_same_origin(request, settings)
        if cross_site is not None:
            return cross_site
        store = _store(request)
        peer_ip = request.client.host if request.client is not None else "unknown"
        retry = store.retry_after(peer_ip)
        if retry is not None:
            return _error(
                request, 429, "admin_rate_limited",
                "Too many failed administrator login attempts.", retry_after=retry,
            )
        payload = await _read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        token = payload.get("token")
        if set(payload.keys()) != {"token"} or not isinstance(token, str) or not 1 <= len(token) <= 512:
            return _error(request, 400, "invalid_request", "Provide the administrator token.")
        if not _secret_equals(token, expected):
            store.record_failure(peer_ip)
            return _error(request, 401, "admin_unauthorized", "Invalid administrator token.")
        store.clear_failures(peer_ip)
        store.delete(request.cookies.get(SESSION_COOKIE_NAME))
        raw_session, session = store.create()
        response = _json_response(
            request, {"configured": True, "authenticated": True, "csrf_token": session.csrf_token}
        )
        response.set_cookie(
            key=SESSION_COOKIE_NAME,
            value=raw_session,
            max_age=_SESSION_TTL_SECONDS,
            path="/admin",
            httponly=True,
            samesite="strict",
            secure=_cookie_secure(request, settings),
        )
        return response

    @router.post("/api/logout")
    async def admin_logout(request: Request) -> JSONResponse:
        _, failure = _require_admin(request, settings, require_csrf=True)
        if failure is not None:
            return failure
        _store(request).delete(request.cookies.get(SESSION_COOKIE_NAME))
        response = _json_response(request, {"authenticated": False})
        response.delete_cookie(
            key=SESSION_COOKIE_NAME,
            path="/admin",
            httponly=True,
            samesite="strict",
            secure=_cookie_secure(request, settings),
        )
        return response

    @router.get("/api/overview")
    async def admin_overview(request: Request, month: str | None = None) -> JSONResponse:
        _, failure = _require_admin(request, settings)
        if failure is not None:
            return failure
        if month is None or month == "":
            period = current_budget_period()
        else:
            try:
                period = parse_period(month)
            except ValueError as error:
                return _error(request, 400, "invalid_period", str(error))
        try:
            async with _db_session(request, snapshot_readonly=True) as session:
                clients = await list_clients(session)
                keys = await list_api_keys(session)
                by_client = await usage_totals_by_client(session, period)
        except RuntimeError:
            return _error(request, 503, "admin_unavailable", "Administrative database is unavailable.")

        overall = empty_usage_totals()
        for totals in by_client.values():
            for key in overall:
                overall[key] += totals[key]

        client_rows = []
        active_clients = 0
        for client in clients:
            if client.disabled_at is None:
                active_clients += 1
            totals = by_client.get(client.id, empty_usage_totals())
            client_rows.append(
                {
                    "client_id": client.id,
                    "name": client.name,
                    "disabled": client.disabled_at is not None,
                    "created_at": client.created_at.isoformat(),
                    "rpm": client.rate_limit_rpm,
                    "burst": client.rate_limit_burst,
                    **_format_client_budget(client.monthly_budget_picousd, totals),
                    "usage": _format_totals(totals),
                }
            )

        active_keys = sum(1 for item in keys if not item["revoked"])
        return _json_response(
            request,
            {
                "period": period.isoformat()[:7],
                "summary": {
                    "total_clients": len(clients),
                    "active_clients": active_clients,
                    "disabled_clients": len(clients) - active_clients,
                    "total_keys": len(keys),
                    "active_keys": active_keys,
                    **_format_totals(overall),
                },
                "clients": client_rows,
                "keys": keys,
                "grafana_url": settings.grafana_url,
            },
        )

    @router.post("/api/clients")
    async def admin_create_client(request: Request) -> JSONResponse:
        _, failure = _require_admin(request, settings, require_csrf=True)
        if failure is not None:
            return failure
        payload = await _read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        try:
            body = _CreateClientBody.model_validate(payload)
        except ValidationError:
            return _error(request, 400, "invalid_request", "Client details are invalid.")
        if not 1 <= body.rpm <= MAX_RATE_LIMIT_RPM or not 1 <= body.burst <= MAX_RATE_LIMIT_BURST:
            return _error(
                request, 400, "invalid_request",
                f"RPM must be 1 to {MAX_RATE_LIMIT_RPM} and burst must be 1 to {MAX_RATE_LIMIT_BURST}.",
            )
        try:
            name = parse_client_name(body.name)
            budget = (
                None if body.monthly_usd is None or body.monthly_usd == ""
                else parse_budget_picousd(body.monthly_usd.strip())
            )
        except ValueError as error:
            return _error(request, 400, "invalid_request", str(error))
        try:
            async with _db_session(request) as session:
                client = await create_client(
                    session, name, rpm=body.rpm, burst=body.burst, monthly_budget_picousd=budget,
                )
        except RuntimeError:
            return _error(request, 503, "admin_unavailable", "Administrative database is unavailable.")
        return _json_response(
            request,
            {
                "client_id": client.id,
                "name": client.name,
                "disabled": client.disabled_at is not None,
                "rpm": client.rate_limit_rpm,
                "burst": client.rate_limit_burst,
                "monthly_budget_picousd": None if client.monthly_budget_picousd is None else str(client.monthly_budget_picousd),
                "monthly_budget_usd": None if client.monthly_budget_picousd is None else format_usd(client.monthly_budget_picousd),
            },
            status_code=201,
        )

    @router.post("/api/clients/{client_id}/keys")
    async def admin_issue_key(request: Request, client_id: int) -> JSONResponse:
        _, failure = _require_admin(request, settings, require_csrf=True)
        if failure is not None:
            return failure
        valid_id = _parse_id(client_id)
        if valid_id is None:
            return _error(request, 400, "invalid_id", "Expected a positive integer client ID.")
        try:
            async with _db_session(request) as session:
                issued = await issue_api_key(session, valid_id)
        except AdminError as error:
            status = 404 if "not found" in str(error).lower() else 409
            return _error(request, status, "admin_operation_failed", str(error))
        except RuntimeError:
            return _error(request, 503, "admin_unavailable", "Administrative database is unavailable.")
        return _json_response(request, issued, status_code=201)

    @router.post("/api/keys/{key_id}/revoke")
    async def admin_revoke_key(request: Request, key_id: int) -> JSONResponse:
        _, failure = _require_admin(request, settings, require_csrf=True)
        if failure is not None:
            return failure
        valid_id = _parse_id(key_id)
        if valid_id is None:
            return _error(request, 400, "invalid_id", "Expected a positive integer key ID.")
        try:
            async with _db_session(request) as session:
                result = await revoke_api_key(session, valid_id)
        except AdminError as error:
            return _error(request, 404, "not_found", str(error))
        except RuntimeError:
            return _error(request, 503, "admin_unavailable", "Administrative database is unavailable.")
        return _json_response(request, result)

    @router.put("/api/clients/{client_id}/budget")
    async def admin_set_budget(request: Request, client_id: int) -> JSONResponse:
        _, failure = _require_admin(request, settings, require_csrf=True)
        if failure is not None:
            return failure
        valid_id = _parse_id(client_id)
        if valid_id is None:
            return _error(request, 400, "invalid_id", "Expected a positive integer client ID.")
        payload = await _read_json_object(request)
        if isinstance(payload, JSONResponse):
            return payload
        try:
            body = _UpdateBudgetBody.model_validate(payload)
        except ValidationError:
            return _error(request, 400, "invalid_request", "Provide a decimal USD budget or 'unlimited'.")
        try:
            budget = None if body.monthly_usd is None else parse_budget_picousd(body.monthly_usd.strip())
        except ValueError as error:
            return _error(request, 400, "invalid_request", str(error))
        try:
            async with _db_session(request) as session:
                client = await set_client_budget(session, valid_id, budget)
        except AdminError as error:
            return _error(request, 404, "not_found", str(error))
        except RuntimeError:
            return _error(request, 503, "admin_unavailable", "Administrative database is unavailable.")
        return _json_response(
            request,
            {
                "client_id": client.id,
                "name": client.name,
                "monthly_budget_picousd": None if client.monthly_budget_picousd is None else str(client.monthly_budget_picousd),
                "monthly_budget_usd": None if client.monthly_budget_picousd is None else format_usd(client.monthly_budget_picousd),
            },
        )

    return router

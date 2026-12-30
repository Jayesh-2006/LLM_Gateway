"""HTTP entry point for authenticated, budgeted chat completions."""

import asyncio
import json
import logging
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_fastapi_instrumentator import Instrumentator
from sqlalchemy import func, select
from starlette.requests import ClientDisconnect

from .admin_web import AdminSessionStore, build_admin_router
from .config import Settings
from .contracts import ApiError, ChatRequest, ErrorResponse, MAX_BODY_BYTES
from .observability.metrics import GatewayMetrics
from .providers.adapter import UpstreamError, create_upstream_transport
from .providers.routing import complete_chat
from .security.auth import AuthenticatedClient, AuthenticationError, authenticate_client
from .security.rate_limit import TokenBucket, create_redis, enforce_rate_limit
from .storage.accounting import Accounting, BudgetError
from .storage.database import create_database_engine, create_session_factory
from .storage.models import UsageAttempt

logger = logging.getLogger("uvicorn.error")


def error_response(
    request: Request, status: int, code: str, message: str, *, retry_after: int | None = None
) -> JSONResponse:
    error_type: Literal["invalid_request_error", "rate_limit_error", "api_error"] = "api_error"
    if status in (400, 404, 413):
        error_type = "invalid_request_error"
    elif status == 429:
        error_type = "rate_limit_error"
    error = ErrorResponse(error=ApiError(type=error_type, code=code, message=message))
    headers = {"X-Request-ID": request.state.request_id}
    if status == 401:
        headers["WWW-Authenticate"] = "Bearer"
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return JSONResponse(
        error.model_dump(),
        status_code=status,
        headers=headers,
    )


async def read_chat(request: Request) -> ChatRequest:
    length = request.headers.get("content-length")
    if length is not None and int(length) > MAX_BODY_BYTES:
        raise HTTPException(413)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > MAX_BODY_BYTES:
            raise HTTPException(413)
        body.extend(chunk)
    return ChatRequest.parse_body(bytes(body))


def create_app() -> FastAPI:
    settings = Settings()
    metrics = GatewayMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = None
        try:
            engine = create_database_engine(settings) if settings.database_url is not None else None
            app.state.sessions = create_session_factory(engine) if engine is not None else None
            async with create_upstream_transport() as upstream, create_redis(settings) as redis:
                app.state.upstream_transport = upstream
                app.state.rate_limiter = TokenBucket(redis)
                yield
        finally:
            if engine is not None:
                await engine.dispose()

    app = FastAPI(
        title=settings.app_name,
        lifespan=lifespan,
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )
    app.state.admin_sessions = AdminSessionStore()
    Instrumentator(
        registry=metrics.registry,
        should_ignore_untemplated=True,
        excluded_handlers=["/metrics", "/admin", "/admin/.*"],
    ).instrument(app).expose(app, include_in_schema=False)
    app.include_router(build_admin_router(settings))

    @app.middleware("http")
    async def identify_request(request: Request, call_next):
        request.state.request_id = uuid4().hex
        try:
            if request.url.path == "/metrics" and app.state.sessions is not None:
                async with asyncio.timeout(2), app.state.sessions() as session:
                    count = await session.scalar(
                        select(func.count()).select_from(UsageAttempt)
                        .where(UsageAttempt.state.in_(("pending", "unresolved")))
                    )
                    metrics.holds.set(count)
            response = await call_next(request)
        except Exception:
            return error_response(request, 500, "internal_error", "An internal gateway error occurred.")
        response.headers["X-Request-ID"] = request.state.request_id
        logger.info(json.dumps({"request_id": request.state.request_id, "status": response.status_code}))
        return response

    @app.exception_handler(AuthenticationError)
    async def authentication_failed(request: Request, error: AuthenticationError) -> JSONResponse:
        return error_response(request, error.status_code, error.code, error.message)

    @app.get("/health")
    async def health() -> dict[str, Literal["ok"]]:
        return {"status": "ok"}

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(
        request: Request,
        client: Annotated[AuthenticatedClient, Depends(authenticate_client)],
    ) -> dict | Response:
        request_id = request.state.request_id
        try:
            body = await read_chat(request)
        except ValueError:
            return error_response(request, 400, "invalid_request", "Request does not match the chat schema.")
        except HTTPException:
            return error_response(request, 413, "request_too_large", "Request body exceeds 1 MiB.")
        except ClientDisconnect:
            return Response(status_code=499, headers={"X-Request-ID": request_id})

        try:
            await enforce_rate_limit(request.app.state.rate_limiter, client)
        except HTTPException as error:
            if error.status_code == 429:
                metrics.record_rejection("client_rate_limited")
                return error_response(
                    request, 429, "client_rate_limited", "The client request rate limit was reached.",
                    retry_after=int(error.headers["Retry-After"]),
                )
            return error_response(request, 503, "rate_limiter_unavailable", "Rate limiting is unavailable.")

        try:
            result = await complete_chat(
                settings=settings, body=body, transport=request.app.state.upstream_transport,
                accounting=Accounting(request.app.state.sessions, client.id, request_id),
                disconnected=request.is_disconnected,
                metrics=metrics,
            )
        except (UpstreamError, BudgetError) as error:
            metrics.record_rejection(error.code)
            return error_response(request, error.status_code, error.code, error.message)
        return result

    return app

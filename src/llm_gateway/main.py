"""HTTP entry point for authenticated, budgeted chat completions."""

from contextlib import asynccontextmanager
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from starlette.requests import ClientDisconnect

from .config import Settings
from .contracts import ApiError, ChatRequest, ErrorResponse, MAX_BODY_BYTES
from .providers.adapter import UpstreamError, create_upstream_transport
from .providers.routing import complete_chat
from .security.auth import AuthenticatedClient, AuthenticationError, authenticate_client
from .security.rate_limit import TokenBucket, create_redis, enforce_rate_limit
from .storage.accounting import Accounting, BudgetError
from .storage.database import create_database_engine, create_session_factory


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

    @app.middleware("http")
    async def identify_request(request: Request, call_next):
        request.state.request_id = uuid4().hex
        try:
            response = await call_next(request)
        except Exception:
            return error_response(request, 500, "internal_error", "An internal gateway error occurred.")
        response.headers["X-Request-ID"] = request.state.request_id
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
            )
        except (UpstreamError, BudgetError) as error:
            return error_response(request, error.status_code, error.code, error.message)
        return result

    return app

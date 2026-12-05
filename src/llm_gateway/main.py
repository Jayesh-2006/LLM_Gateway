import asyncio
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from opentelemetry.sdk.trace.export import SpanExporter
from opentelemetry.trace import SpanKind
from prometheus_client import CONTENT_TYPE_LATEST
from redis.asyncio import Redis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from llm_gateway.storage.accounting import Accounting, BudgetError
from llm_gateway.providers.adapter import UpstreamError, create_upstream_transport
from llm_gateway.security.auth import AuthenticatedClient, AuthenticationError, authenticate_client
from llm_gateway.config import Settings
from llm_gateway.contracts import ApiError, ChatRequest, ChatResponse, ErrorResponse
from llm_gateway.storage.database import create_database_engine, create_session_factory
from llm_gateway.observability.metrics import GatewayMetrics
from llm_gateway.security.rate_limit import TokenBucket
from llm_gateway.providers.routing import complete_chat
from llm_gateway.observability.tracing import GatewayTracing, log_event, request_trace_context, span_outcome


_REDIS_TIMEOUT_SECONDS = 2.0
_CHAT_PATH = "/v1/chat/completions"
_TELEMETRY_ROUTES = {
    ("POST", _CHAT_PATH): ("chat", f"POST {_CHAT_PATH}"),
    ("GET", "/health"): ("health", "GET /health"),
}


class RequestTelemetry:
    """Observe one ASGI exchange with fixed route names and no request payload."""

    def __init__(self, app: ASGIApp, *, tracing: GatewayTracing, metrics: GatewayMetrics) -> None:
        self.app = app
        self.tracing = tracing
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or (scope["method"] == "GET" and scope["path"] == "/metrics"):
            await self.app(scope, receive, send)
            return

        route, name = _TELEMETRY_ROUTES.get((scope["method"], scope["path"]), ("other", "gateway.http"))
        state = scope.setdefault("state", {})
        request_id = state["request_id"] = uuid4().hex
        started = perf_counter()
        status = 500
        response_started = False

        async def observe_response(message: Message) -> None:
            nonlocal status, response_started
            if message["type"] == "http.response.start":
                response_started = True
                status = message["status"]
            await send(message)

        self.metrics.start_request(route)
        with self.tracing.span(
            name,
            kind=SpanKind.SERVER,
            context=request_trace_context(Headers(scope=scope).get("traceparent")),
            attributes={"gateway.route": route, "gateway.request_id": request_id},
        ) as span:
            try:
                await self.app(scope, receive, observe_response)
            except asyncio.CancelledError:
                status = 499
                state["error_code"] = "client_cancelled"
                raise
            except Exception:
                state["error_code"] = "internal_error"
                if response_started:
                    raise RuntimeError("Gateway failed after starting the response.") from None
                response = error_response(Request(scope), 500, "internal_error", "An internal gateway error occurred.")
                await response(scope, receive, observe_response)
            finally:
                duration = perf_counter() - started
                code = state.get("error_code")
                if status >= 400 and code is None:
                    code = "http_error"
                span.set_attribute("http.response.status_code", status)
                span_outcome(span, "success" if code is None else "failure", code)
                self.metrics.finish_request(route, status, duration, code)
                log_event(
                    "gateway.request", request_id=request_id, route=route, status=status,
                    error_code=code, duration_ms=round(duration * 1000, 3),
                )


def error_response(
    request: Request, status: int, code: str, message: str, *, retry_after: int | None = None
) -> JSONResponse:
    error_type: Literal["invalid_request_error", "rate_limit_error", "api_error"] = "api_error"
    if status in (400, 404):
        error_type = "invalid_request_error"
    elif status == 429:
        error_type = "rate_limit_error"
    error = ErrorResponse(error=ApiError(type=error_type, code=code, message=message))
    request.state.error_code = code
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


async def wait_for_disconnect(request: Request, disconnected: asyncio.Event) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass
    disconnected.set()


def create_app(*, trace_exporter: SpanExporter | None = None) -> FastAPI:
    settings = Settings()
    tracing = GatewayTracing(settings.trace_exporter, exporter=trace_exporter)
    metrics = GatewayMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = None
        try:
            engine = create_database_engine(settings) if settings.database_url is not None else None
            app.state.sessions = create_session_factory(engine) if engine is not None else None
            async with (
                create_upstream_transport() as upstream,
                Redis.from_url(
                    settings.redis_url.get_secret_value(),
                    socket_connect_timeout=_REDIS_TIMEOUT_SECONDS,
                    socket_timeout=_REDIS_TIMEOUT_SECONDS,
                    retry=Retry(NoBackoff(), 0),
                ) as redis,
            ):
                app.state.upstream_transport = upstream
                app.state.rate_limiter = TokenBucket(redis)
                yield
        finally:
            try:
                if engine is not None:
                    await engine.dispose()
            finally:
                await asyncio.to_thread(tracing.shutdown)

    app = FastAPI(
        title=settings.app_name,
        lifespan=lifespan,
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )
    app.state.tracing = tracing
    app.add_middleware(RequestTelemetry, tracing=tracing, metrics=metrics)

    @app.get("/health")
    async def health() -> dict[str, Literal["ok"]]:
        return {"status": "ok"}

    @app.get("/metrics", include_in_schema=False)
    async def prometheus_metrics() -> Response:
        return Response(metrics.exposition(), headers={"Content-Type": CONTENT_TYPE_LATEST})

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, _error: RequestValidationError) -> JSONResponse:
        return error_response(request, 400, "invalid_request", "Request does not match the chat schema.")

    @app.exception_handler(AuthenticationError)
    async def authentication_failed(request: Request, error: AuthenticationError) -> JSONResponse:
        return error_response(request, error.status_code, error.code, error.message)

    @app.post(
        _CHAT_PATH,
        response_model=ChatResponse,
        responses={
            status: {"model": ErrorResponse}
            for status in (400, 401, 404, 429, 502, 503, 504, "default")
        },
    )
    async def chat(
        body: ChatRequest,
        request: Request,
        response: Response,
        client: Annotated[AuthenticatedClient, Depends(authenticate_client)],
    ) -> ChatResponse | Response:
        request_id = request.state.request_id
        if body.model != settings.model_alias:
            return error_response(
                request, 404, "model_not_found", "The requested model alias is unknown."
            )

        with tracing.span("gateway.rate_limit") as rate_span:
            try:
                async with asyncio.timeout(_REDIS_TIMEOUT_SECONDS):
                    retry_after = await request.app.state.rate_limiter.acquire(client.id, client.rpm, client.burst)
            except (RedisError, TimeoutError):
                span_outcome(rate_span, "unavailable", "rate_limiter_unavailable")
                return error_response(request, 503, "rate_limiter_unavailable", "Rate limiting is unavailable.")
            if retry_after is not None:
                span_outcome(rate_span, "rejected", "client_rate_limited")
                return error_response(
                    request, 429, "client_rate_limited", "The client request rate limit was reached.",
                    retry_after=retry_after,
                )
            span_outcome(rate_span, "admitted")

        disconnected = asyncio.Event()
        disconnect_watcher = asyncio.create_task(wait_for_disconnect(request, disconnected))
        completion = asyncio.create_task(
            complete_chat(
                settings=settings, body=body, request_id=request_id,
                disconnected=disconnected,
                accounting=Accounting(request.app.state.sessions, client.id, request_id),
                tracing=tracing, metrics=metrics, transport=request.app.state.upstream_transport,
            )
        )
        try:
            done, _ = await asyncio.wait(
                (completion, disconnect_watcher), return_when=asyncio.FIRST_COMPLETED
            )
            if disconnect_watcher in done:
                disconnect_watcher.result()
                request.state.error_code = "client_cancelled"
                return Response(status_code=499, headers={"X-Request-ID": request_id})

            result = completion.result()
        except (UpstreamError, BudgetError) as error:
            return error_response(request, error.status_code, error.code, error.message)
        finally:
            for task in (completion, disconnect_watcher):
                if not task.done():
                    task.cancel()
            await asyncio.gather(completion, disconnect_watcher, return_exceptions=True)
        response.headers["X-Request-ID"] = request_id
        return result

    return app

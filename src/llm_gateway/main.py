import asyncio
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from llm_gateway.adapter import UpstreamError
from llm_gateway.config import Settings
from llm_gateway.contracts import ApiError, ChatRequest, ChatResponse, ErrorResponse
from llm_gateway.routing import AttemptRecord, complete_chat


def error_response(status: int, code: str, message: str, request_id: str) -> JSONResponse:
    error_type: Literal["invalid_request_error", "rate_limit_error", "api_error"] = "api_error"
    if status in (400, 404):
        error_type = "invalid_request_error"
    elif status == 429:
        error_type = "rate_limit_error"
    error = ErrorResponse(error=ApiError(type=error_type, code=code, message=message))
    return JSONResponse(
        error.model_dump(),
        status_code=status,
        headers={"X-Request-ID": request_id},
    )


async def wait_for_disconnect(request: Request, disconnected: asyncio.Event) -> None:
    while (await request.receive())["type"] != "http.disconnect":
        pass
    disconnected.set()


def create_app() -> FastAPI:
    settings = Settings()
    app = FastAPI(
        title=settings.app_name,
        telemetry={"tracing": False, "metrics": False, "logs": False},
    )

    @app.get("/health")
    async def health() -> dict[str, Literal["ok"]]:
        return {"status": "ok"}

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _error: RequestValidationError) -> JSONResponse:
        return error_response(400, "invalid_request", "Request does not match the chat schema.", uuid4().hex)

    @app.post(
        "/v1/chat/completions",
        response_model=ChatResponse,
        responses={
            status: {"model": ErrorResponse}
            for status in (400, 404, 429, 502, 503, 504, "default")
        },
    )
    async def chat(
        body: ChatRequest, request: Request, response: Response
    ) -> ChatResponse | Response:
        request_id = uuid4().hex
        if body.model != settings.model_alias:
            return error_response(
                404, "model_not_found", "The requested model alias is unknown.", request_id
            )

        attempts: list[AttemptRecord] = []
        request.state.attempts = attempts
        disconnected = asyncio.Event()
        disconnect_watcher = asyncio.create_task(wait_for_disconnect(request, disconnected))
        completion = asyncio.create_task(
            complete_chat(
                settings=settings, body=body, request_id=request_id,
                disconnected=disconnected, attempts=attempts,
            )
        )
        try:
            done, _ = await asyncio.wait(
                (completion, disconnect_watcher), return_when=asyncio.FIRST_COMPLETED
            )
            if disconnect_watcher in done:
                disconnect_watcher.result()
                return Response(status_code=499, headers={"X-Request-ID": request_id})

            result = completion.result()
        except UpstreamError as error:
            return error_response(error.status_code, error.code, error.message, request_id)
        finally:
            for task in (completion, disconnect_watcher):
                if not task.done():
                    task.cancel()
            await asyncio.gather(completion, disconnect_watcher, return_exceptions=True)
        response.headers["X-Request-ID"] = request_id
        return result

    return app

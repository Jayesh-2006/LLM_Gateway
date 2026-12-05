"""Send one local upstream attempt through LiteLLM's async completion SDK."""

import asyncio
import json
import logging
import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Literal

import httpx

# Apply SDK process settings before import. The gateway loads its own settings.
os.environ["LITELLM_MODE"] = "PRODUCTION"
os.environ["LITELLM_OFFLINE_MODE"] = "true"
os.environ["LITELLM_SUPPRESS_STARTUP_OUTPUT"] = "true"
logging.getLogger("LiteLLM").disabled = True

import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler


litellm.suppress_debug_info = True
_MAX_UPSTREAM_BYTES = 1024 * 1024
_MAX_REPORTED_TOKENS = 2**31 - 1
_ERROR_USAGE_TIMEOUT_SECONDS = 0.1
_FINISH_REASONS = {"stop", "length"}
_USAGE_KEYS = ("prompt_tokens", "completion_tokens", "total_tokens")
_GEMINI_USAGE_KEYS = ("promptTokenCount", "candidatesTokenCount", "totalTokenCount")


def create_upstream_transport() -> httpx.AsyncHTTPTransport:
    return httpx.AsyncHTTPTransport(
        verify=httpx.create_ssl_context(trust_env=False),
        retries=0,
        trust_env=False,
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=5.0),
    )


@dataclass
class AttemptObservation:
    dispatched: bool = False
    usage: dict[str, int] | None = None
    disconnected: asyncio.Event | None = None
    raw_status: int | None = None


class UpstreamError(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        outcome: Literal["explicit_rejection", "ambiguous", "not_dispatched"] = "ambiguous",
        fallback_eligible: bool = False,
        usage: dict[str, int] | None = None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.outcome = outcome
        self.fallback_eligible = fallback_eligible
        self.usage = usage


def _invalid_response() -> UpstreamError:
    return UpstreamError(502, "upstream_invalid_response", "The upstream returned an invalid completion.")


def _timeout() -> UpstreamError:
    return UpstreamError(504, "upstream_timeout", "The upstream request timed out.")


def _connection_error() -> UpstreamError:
    return UpstreamError(502, "upstream_connection_error", "The upstream connection failed.")


def _read_usage(payload: object, gemini: bool) -> dict[str, int] | None:
    if not isinstance(payload, dict):
        return None
    raw_usage = payload.get("usageMetadata" if gemini else "usage")
    keys = _GEMINI_USAGE_KEYS if gemini else _USAGE_KEYS
    if not isinstance(raw_usage, dict) or any(
        type(raw_usage.get(key)) is not int or not 0 <= raw_usage[key] <= _MAX_REPORTED_TOKENS
        for key in keys
    ):
        return None
    return {name: raw_usage[key] for name, key in zip(_USAGE_KEYS, keys, strict=True)}


async def _read_json(response: httpx.Response) -> tuple[object, bytes]:
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise _invalid_response()

    body = bytearray()
    async for chunk in response.aiter_raw():
        if len(body) + len(chunk) > _MAX_UPSTREAM_BYTES:
            raise _invalid_response()
        body.extend(chunk)
    try:
        return json.loads(body), bytes(body)
    except (ValueError, RecursionError):
        raise _invalid_response() from None


def _validate_wire_completion(
    payload: object, gemini: bool, usage: dict[str, int] | None
) -> None:
    """Reject markers the SDK can replace or drop during normalization."""
    if not isinstance(payload, dict) or "error" in payload or "continuationToken" in payload:
        raise _invalid_response()

    choice_key = "candidates" if gemini else "choices"
    choices = payload.get(choice_key)
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise _invalid_response()
    choice = choices[0]

    if gemini:
        if choice.get("finishReason") not in ("STOP", "MAX_TOKENS") or "continuationToken" in choice:
            raise _invalid_response()
        if usage is None:
            raise _invalid_response()
    else:
        message = choice.get("message")
        if (
            not isinstance(payload.get("id"), str)
            or not payload["id"].strip()
            or payload.get("object") != "chat.completion"
            or type(payload.get("created")) is not int
            or type(choice.get("index")) is not int
            or choice["index"] != 0
            or choice.get("finish_reason") not in ("stop", "length")
            or not isinstance(message, dict)
            or message.get("role") != "assistant"
            or not isinstance(message.get("content"), str)
        ):
            raise _invalid_response()
        if payload.get("usage") is not None and usage is None:
            raise _invalid_response()


class _OneDispatchTransport(httpx.AsyncBaseTransport):
    """A single SDK call's dispatch guard over a borrowed transport."""

    def __init__(
        self,
        base_url: str,
        upstream: httpx.AsyncBaseTransport,
        *,
        gemini: bool,
        observation: AttemptObservation,
        request_id: str | None,
        attempt_id: str | None,
    ):
        self.upstream = upstream
        self.origin = httpx.URL(base_url)
        self.gemini = gemini
        self.observation = observation
        self.request_id = request_id
        self.attempt_id = attempt_id
        self.error: UpstreamError | None = None

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        try:
            return await self._dispatch(request)
        except UpstreamError as error:
            # Keep the original safe outcome if LiteLLM remaps or swallows an error.
            if self.error is None:
                self.error = error
            raise
        except httpx.TimeoutException:
            self.error = _timeout()
            raise self.error from None
        except httpx.RequestError:
            self.error = _connection_error()
            raise self.error from None

    async def _dispatch(self, request: httpx.Request) -> httpx.Response:
        if self.observation.disconnected is not None and self.observation.disconnected.is_set():
            raise asyncio.CancelledError
        if (
            self.observation.dispatched
            or request.method != "POST"
            or request.url.scheme != "http"
            or request.url.host != "127.0.0.1"
            or request.url.host != self.origin.host
            or request.url.port != self.origin.port
        ):
            raise _invalid_response()

        request.headers["accept-encoding"] = "identity"
        if self.request_id is not None:
            request.headers["X-Request-ID"] = self.request_id
        if self.attempt_id is not None:
            request.headers["X-Attempt-ID"] = self.attempt_id
        self.observation.dispatched = True
        response = await self.upstream.handle_async_request(request)
        self.observation.raw_status = response.status_code
        try:
            media_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if response.status_code >= 400 and media_type == "application/json":
                # Read only the usage fields. Keep classification based on the raw status.
                try:
                    async with asyncio.timeout(_ERROR_USAGE_TIMEOUT_SECONDS):
                        payload, _ = await _read_json(response)
                        self.observation.usage = _read_usage(payload, self.gemini)
                except (UpstreamError, httpx.RequestError, TimeoutError):
                    pass
            if response.status_code == 429:
                raise UpstreamError(
                    429, "upstream_rate_limited", "The upstream rate limit was reached.",
                    outcome="explicit_rejection", fallback_eligible=True,
                )
            if response.status_code == 503:
                raise UpstreamError(
                    503, "upstream_unavailable", "The upstream is unavailable.",
                    outcome="explicit_rejection", fallback_eligible=True,
                )
            if 300 <= response.status_code < 400:
                raise _invalid_response()
            if response.status_code != 200:
                if 400 <= response.status_code < 500 and response.status_code != 408:
                    raise UpstreamError(
                        502, "upstream_error", "The upstream rejected the request.",
                        outcome="explicit_rejection",
                    )
                raise UpstreamError(502, "upstream_error", "The upstream request failed.")
            payload, body = await _read_json(response)
            self.observation.usage = _read_usage(payload, self.gemini)
            _validate_wire_completion(payload, self.gemini, self.observation.usage)

            return httpx.Response(200, headers=response.headers, content=body)
        finally:
            await response.aclose()


async def complete(
    *,
    upstream_model: str,
    base_url: str,
    timeout: float,
    messages: list[dict[str, str]],
    max_tokens: int | None,
    temperature: float | None,
    request_id: str | None = None,
    attempt_id: str | None = None,
    observation: AttemptObservation | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict:
    if observation is None:
        observation = AttemptObservation()
    # Standalone calls own their transport. Gateway attempts borrow the lifespan pool.
    async with (nullcontext(transport) if transport is not None else create_upstream_transport()) as upstream:
        guard = _OneDispatchTransport(
            base_url, upstream, gemini=upstream_model.startswith("gemini/"),
            observation=observation, request_id=request_id, attempt_id=attempt_id,
        )
        # Closing the handler closes the guard, whose inherited aclose is a no-op.
        client = AsyncHTTPHandler(transport=guard, follow_redirects=False, timeout=timeout)
        try:
            async with asyncio.timeout(timeout):
                result = await litellm.acompletion(
                    model=upstream_model,
                    messages=messages,
                    api_base=base_url,
                    api_key="loopback-only",
                    timeout=timeout,
                    num_retries=0,
                    max_retries=0,
                    client=client,
                    stream=False,
                    caching=False,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    **{"no-log": True},
                )
            if guard.error is not None:
                raise guard.error
            return _normalize_completion(result, observation)
        except Exception as exc:
            error = guard.error
            if error is None:
                if isinstance(exc, UpstreamError):
                    error = exc
                elif isinstance(exc, (TimeoutError, litellm.Timeout)):
                    error = _timeout()
                else:
                    error = _invalid_response()
            if not observation.dispatched:
                error.outcome = "not_dispatched"
            error.usage = observation.usage
            raise error from None
        finally:
            await client.close()


def _normalize_completion(result: object, observation: AttemptObservation) -> dict:
    if not observation.dispatched or not isinstance(result, litellm.ModelResponse):
        raise _invalid_response()

    data = result.model_dump()
    choices = data.get("choices") or []
    if len(choices) != 1 or not isinstance(choices[0], dict):
        raise _invalid_response()
    choice = choices[0]
    message = choice.get("message")
    finish_reason = choice.get("finish_reason")
    if (
        not isinstance(message, dict)
        or message.get("role") != "assistant"
        or not isinstance(message.get("content"), str)
        or not message["content"].strip()
        or message.get("tool_calls")
        or message.get("function_call")
        or message.get("refusal")
        or finish_reason not in _FINISH_REASONS
    ):
        raise _invalid_response()

    return {
        "id": data.get("id"),
        "object": "chat.completion",
        "created": data.get("created"),
        "model": data.get("model"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": message["content"]},
                "finish_reason": finish_reason,
            }
        ],
        "usage": observation.usage,
    }

"""Send one guarded upstream attempt through LiteLLM's async completion SDK."""

import asyncio
import json
import logging
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from time import monotonic
from typing import Literal

import httpx
from openai import AsyncOpenAI

from ..config import Deployment
from ..contracts import ChatRequest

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
    priceable: bool = True
    usage_present: bool = False
    request_id: str | None = None
    attempt_id: str | None = None
    disconnected: Callable[[], Awaitable[bool]] | None = None
    raw_status: int | None = None
    started_at: float = field(default_factory=monotonic)
    handoff_ms: float | None = None
    headers_ms: float | None = None
    body_ms: float | None = None
    sdk_ms: float | None = None

    def elapsed_ms(self) -> float:
        return round((monotonic() - self.started_at) * 1000, 3)

    def timeout_details(self) -> dict:
        # Milestones are cumulative from the start of the SDK call.
        stage = "sdk_prepare"
        if self.handoff_ms is not None:
            stage = "response_headers"
        if self.headers_ms is not None:
            stage = "response_body"
        if self.body_ms is not None:
            stage = "sdk_normalization"
        if self.sdk_ms is not None:
            stage = "sdk_cleanup"
        return {
            "stage": stage, "elapsed_ms": self.elapsed_ms(),
            "handoff_ms": self.handoff_ms, "headers_ms": self.headers_ms,
            "body_ms": self.body_ms, "sdk_ms": self.sdk_ms,
        }


class UpstreamError(Exception):
    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        *,
        outcome: Literal["explicit_rejection", "ambiguous", "not_dispatched"] = "ambiguous",
        fallback_eligible: bool = False,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.outcome = outcome
        self.fallback_eligible = fallback_eligible


def _invalid_response() -> UpstreamError:
    return UpstreamError(502, "upstream_invalid_response", "The upstream returned an invalid completion.")


def _timeout() -> UpstreamError:
    return UpstreamError(504, "upstream_timeout", "The upstream request timed out.")


def _connection_error() -> UpstreamError:
    return UpstreamError(502, "upstream_connection_error", "The upstream connection failed.")


def _token_count(value: object) -> bool:
    return type(value) is int and 0 <= value <= _MAX_REPORTED_TOKENS


def _read_usage(payload: object, provider: str, observation: AttemptObservation) -> dict[str, int] | None:
    if not isinstance(payload, dict):
        return None
    usage_key = "usageMetadata" if provider == "gemini" else "usage"
    raw_usage = payload.get(usage_key)
    observation.usage_present = usage_key in payload
    if not isinstance(raw_usage, dict):
        return None
    if provider == "anthropic":
        keys = ("input_tokens", "output_tokens")
        cache = [raw_usage.get(key) for key in ("cache_creation_input_tokens", "cache_read_input_tokens")]
        if not all(_token_count(raw_usage.get(key)) for key in keys):
            return None
        if any(value is not None and not _token_count(value) for value in cache):
            return None
        cached = sum(value for value in cache if value is not None)
        input_tokens = raw_usage["input_tokens"] + cached
        output_tokens = raw_usage["output_tokens"]
        if not _token_count(input_tokens + output_tokens):
            return None
        cache_creation = raw_usage.get("cache_creation")
        reported_writes = isinstance(cache_creation, dict) and any(cache_creation.values())
        observation.priceable = (
            not (cached or reported_writes or raw_usage.get("server_tool_use"))
            and raw_usage.get("service_tier") in (None, "standard")
            and raw_usage.get("speed") in (None, "standard")
            and raw_usage.get("inference_geo") in (None, "global")
        )
        return dict(zip(_USAGE_KEYS, (input_tokens, output_tokens, input_tokens + output_tokens), strict=True))
    if provider == "gemini":
        keys = _GEMINI_USAGE_KEYS
        observation.priceable = not any(
            raw_usage.get(key, 0) != 0 for key in ("cachedContentTokenCount", "thoughtsTokenCount", "toolUsePromptTokenCount")
        )
    else:
        keys = _USAGE_KEYS
        # Prompt-cache, audio and speculation can use different provider price classes.
        standard_tiers = (None, "default", "on_demand") if provider == "groq" else (None, "default")
        observation.priceable = payload.get("service_tier") in standard_tiers
        if any(raw_usage.get(key) for key in (
            "cached_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
        )):
            observation.priceable = False
        for detail_key in ("prompt_tokens_details", "completion_tokens_details"):
            detail = raw_usage.get(detail_key)
            if detail is not None and (
                not isinstance(detail, dict)
                or any(value != 0 for key, value in detail.items() if key != "reasoning_tokens")
            ):
                observation.priceable = False
    if any(not _token_count(raw_usage.get(key)) for key in keys):
        return None
    return dict(zip(_USAGE_KEYS, (raw_usage[key] for key in keys), strict=True))


async def _read_json(response: httpx.Response, observation: AttemptObservation) -> tuple[object, bytes]:
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        raise _invalid_response()

    body = bytearray()
    async for chunk in response.aiter_raw():
        if len(body) + len(chunk) > _MAX_UPSTREAM_BYTES:
            raise _invalid_response()
        body.extend(chunk)
    observation.body_ms = observation.elapsed_ms()
    try:
        return json.loads(body), bytes(body)
    except (ValueError, RecursionError):
        raise _invalid_response() from None


class _OneDispatchTransport(httpx.AsyncBaseTransport):
    """A single SDK call's dispatch guard over a borrowed transport."""

    def __init__(
        self, deployment: Deployment, upstream: httpx.AsyncBaseTransport, observation: AttemptObservation,
    ):
        self.upstream = upstream
        self.origin = httpx.URL(str(deployment.base_url).rstrip("/"))
        self.provider = deployment.provider
        self.model_name = deployment.model.split("/", 1)[1]
        self.observation = observation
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
        if self.observation.disconnected is not None and await self.observation.disconnected():
            raise UpstreamError(499, "client_cancelled", "The client disconnected.", outcome="not_dispatched")
        if (
            self.observation.dispatched
            or request.method != "POST"
            or request.url.scheme != self.origin.scheme
            or request.url.host != self.origin.host
            or request.url.port != self.origin.port
            or request.url.userinfo
        ):
            raise _invalid_response()
        if self.origin.scheme == "https":
            if self.provider == "anthropic":
                expected_path = "/v1/messages"
            elif self.provider == "gemini":
                expected_path = f"{self.origin.path}/models/{self.model_name}:generateContent"
            else:
                expected_path = f"{self.origin.path}/chat/completions"
            if request.url.path != expected_path:
                raise _invalid_response()

        request.headers["accept-encoding"] = "identity"
        if self.observation.request_id is not None:
            request.headers["X-Request-ID"] = self.observation.request_id
        if self.observation.attempt_id is not None:
            request.headers["X-Attempt-ID"] = self.observation.attempt_id
        self.observation.dispatched = True
        self.observation.handoff_ms = self.observation.elapsed_ms()
        response = await self.upstream.handle_async_request(request)
        self.observation.headers_ms = self.observation.elapsed_ms()
        self.observation.raw_status = response.status_code
        try:
            media_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if response.status_code >= 400 and media_type == "application/json":
                # Read only the usage fields. Keep classification based on the raw status.
                try:
                    async with asyncio.timeout(_ERROR_USAGE_TIMEOUT_SECONDS):
                        payload, _ = await _read_json(response, self.observation)
                        self.observation.usage = _read_usage(payload, self.provider, self.observation)
                except (UpstreamError, httpx.RequestError, TimeoutError):
                    self.observation.usage_present = True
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
            payload, body = await _read_json(response, self.observation)
            self.observation.usage = _read_usage(payload, self.provider, self.observation)
            if not isinstance(payload, dict) or "error" in payload:
                raise _invalid_response()
            choices = payload.get("candidates" if self.provider == "gemini" else "choices")
            if self.provider != "anthropic" and (
                not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict)
            ):
                raise _invalid_response()
            if self.provider not in {"anthropic", "gemini"} and (
                not payload.get("id") or payload.get("object") != "chat.completion"
                or not choices[0].get("finish_reason") or not isinstance(choices[0].get("message"), dict)
                or choices[0]["message"].get("role") != "assistant"
            ):
                raise _invalid_response()
            return httpx.Response(200, headers=response.headers, content=body)
        finally:
            await response.aclose()


def _public_response(result: litellm.ModelResponse, alias: str) -> dict:
    if not isinstance(result, litellm.ModelResponse):
        raise _invalid_response()
    data = result.model_dump(include={
        "id": True,
        "object": True,
        "created": True,
        "system_fingerprint": True,
        "choices": {"__all__": {
            "index": True,
            "finish_reason": True,
            "logprobs": True,
            "message": {
                "role": True,
                "content": True,
                "refusal": True,
                "tool_calls": {"__all__": {
                    "id": True, "type": True, "function": {"name", "arguments"},
                }},
            },
        }},
        "usage": {
            "prompt_tokens", "completion_tokens", "total_tokens",
            "prompt_tokens_details", "completion_tokens_details",
        },
    })
    choices = data.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise _invalid_response()
    choice = choices[0]
    message = choice["message"]
    if message.get("role") != "assistant" or not choice.get("finish_reason"):
        raise _invalid_response()
    if message.get("content") is None and not (message.get("tool_calls") or message.get("refusal")):
        raise _invalid_response()
    data["model"] = alias
    return data


async def complete(
    deployment: Deployment,
    body: ChatRequest,
    *,
    timeout: float,
    transport: httpx.AsyncBaseTransport,
    observation: AttemptObservation | None = None,
    hosted_enabled: bool = False,
) -> dict:
    if deployment.live and type(transport) is not httpx.MockTransport and not (
        hosted_enabled and observation is not None and observation.attempt_id
    ):
        raise UpstreamError(503, "hosted_disabled", "Hosted requests are disabled.", outcome="not_dispatched")
    key = deployment.api_key()
    if key is None:
        raise UpstreamError(
            503, "upstream_credentials_unavailable", "Upstream credentials are unavailable.",
            outcome="not_dispatched",
        )
    if body.output_limit > deployment.max_output_tokens:
        raise ValueError("Output limit exceeds the deployment ceiling.")
    options = body.model_dump(exclude={"model", "stream", "n"}, exclude_none=True)
    if body.max_completion_tokens is None:
        options["max_tokens"] = body.output_limit
    supported = litellm.get_supported_openai_params(model=deployment.model)
    if not supported or options.keys() - {"messages"} - set(supported):
        raise ValueError("Unsupported generation parameter.")

    guard = _OneDispatchTransport(deployment, transport, observation or AttemptObservation())
    guard.observation.started_at = monotonic()
    base_url = str(deployment.base_url).rstrip("/")
    if deployment.provider == "openai":
        client = AsyncOpenAI(
            api_key=key.get_secret_value(), base_url=base_url, max_retries=0, timeout=timeout,
            http_client=httpx.AsyncClient(transport=guard, follow_redirects=False, trust_env=False),
        )
    else:
        client = AsyncHTTPHandler(transport=guard, follow_redirects=False, timeout=timeout)
    try:
        async with asyncio.timeout(timeout):
            result = await litellm.acompletion(
                model=deployment.model,
                api_base=base_url,
                api_key=key.get_secret_value(),
                timeout=timeout,
                num_retries=0,
                max_retries=0,
                client=client,
                stream=False,
                caching=False,
                drop_params=False,
                **options,
                **{"no-log": True},
            )
        guard.observation.sdk_ms = guard.observation.elapsed_ms()
        if guard.error is not None or not guard.observation.dispatched:
            raise guard.error or _invalid_response()
        public = _public_response(result, body.model)
        if guard.observation.usage is None:
            public["usage"] = None
        return public
    except Exception as exc:
        error = guard.error
        if error is None and isinstance(exc, litellm.UnsupportedParamsError):
            raise ValueError("Unsupported generation parameter.") from None
        if error is None:
            error = _timeout() if isinstance(exc, (TimeoutError, litellm.Timeout)) else _invalid_response()
        if not guard.observation.dispatched:
            error.outcome = "not_dispatched"
        raise error from None
    finally:
        await client.close()

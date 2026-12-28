"""Send one guarded upstream attempt through LiteLLM's async completion SDK."""

import asyncio
import json
import logging
import os
from dataclasses import dataclass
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


class _OneDispatchTransport(httpx.AsyncBaseTransport):
    """A single SDK call's dispatch guard over a borrowed transport."""

    def __init__(self, deployment: Deployment, upstream: httpx.AsyncBaseTransport):
        self.upstream = upstream
        self.origin = httpx.URL(str(deployment.base_url).rstrip("/"))
        self.provider = deployment.provider
        self.model_name = deployment.model.split("/", 1)[1]
        self.observation = AttemptObservation()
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
        self.observation.dispatched = True
        response = await self.upstream.handle_async_request(request)
        self.observation.raw_status = response.status_code
        try:
            if response.status_code != 200:
                raise UpstreamError(502, "upstream_error", "The upstream request failed.")
            payload, body = await _read_json(response)
            if not isinstance(payload, dict) or "error" in payload:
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
) -> dict:
    # Only in-memory fixtures can exercise hosted deployments before accounting is wired in.
    if deployment.live and type(transport) is not httpx.MockTransport:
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

    guard = _OneDispatchTransport(deployment, transport)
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
        if guard.error is not None or not guard.observation.dispatched:
            raise guard.error or _invalid_response()
        return _public_response(result, body.model)
    except Exception as exc:
        error = guard.error
        if error is None:
            error = _timeout() if isinstance(exc, (TimeoutError, litellm.Timeout)) else _invalid_response()
        if not guard.observation.dispatched:
            error.outcome = "not_dispatched"
        raise error from None
    finally:
        await client.close()

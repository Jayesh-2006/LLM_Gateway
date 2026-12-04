"""Try a compatible ordered deployment pool within one request's limits."""

import asyncio
from dataclasses import dataclass
from typing import Literal

from pydantic import ValidationError

from llm_gateway.adapter import AttemptObservation, UpstreamError, complete
from llm_gateway.config import Settings
from llm_gateway.contracts import ChatRequest, ChatResponse


@dataclass(frozen=True)
class AttemptRecord:
    request_id: str
    attempt_id: str
    deployment: str
    outcome: Literal["success", "explicit_rejection", "ambiguous", "not_dispatched"]
    usage: dict[str, int] | None
    error_code: str | None
    dispatched: bool


async def complete_chat(
    *,
    settings: Settings,
    body: ChatRequest,
    request_id: str,
    disconnected: asyncio.Event,
    attempts: list[AttemptRecord],
) -> ChatResponse:
    loop = asyncio.get_running_loop()
    expires_at = loop.time() + settings.total_timeout_seconds
    total_timeout = asyncio.timeout_at(expires_at)
    messages = [message.model_dump() for message in body.messages]
    pool = settings.deployment_pool[: settings.max_attempts]

    try:
        async with total_timeout:
            for ordinal, deployment in enumerate(pool, start=1):
                if ordinal > 1:
                    # Let the ASGI disconnect observer run before another dispatch.
                    await asyncio.sleep(0)
                if disconnected.is_set():
                    raise asyncio.CancelledError
                remaining = expires_at - loop.time()
                if remaining <= 0:
                    raise TimeoutError

                attempt_id = f"{request_id}-{ordinal}"
                observation = AttemptObservation(disconnected=disconnected)
                outcome = "not_dispatched"
                usage = None
                error_code = None
                try:
                    payload = await complete(
                        upstream_model=deployment.model,
                        base_url=str(deployment.base_url).rstrip("/"),
                        timeout=min(settings.upstream_timeout_seconds, remaining),
                        messages=messages,
                        max_tokens=body.max_tokens,
                        temperature=body.temperature,
                        request_id=request_id,
                        attempt_id=attempt_id,
                        observation=observation,
                    )
                    payload["model"] = settings.model_alias
                    result = ChatResponse.model_validate(payload)
                    outcome = "success"
                    usage = result.usage.model_dump() if result.usage is not None else None
                    return result
                except UpstreamError as error:
                    outcome, error_code, usage = error.outcome, error.code, error.usage
                    if not error.fallback_eligible or ordinal == len(pool):
                        raise
                except ValidationError:
                    outcome, error_code = "ambiguous", "invalid_upstream_response"
                    raise UpstreamError(
                        502,
                        error_code,
                        "Upstream returned an invalid completion.",
                        usage=observation.usage,
                    ) from None
                except asyncio.CancelledError:
                    outcome = "ambiguous" if observation.dispatched else "not_dispatched"
                    error_code = "upstream_timeout" if total_timeout.expired() else "client_cancelled"
                    raise
                finally:
                    attempts.append(
                        AttemptRecord(
                            request_id=request_id,
                            attempt_id=attempt_id,
                            deployment=deployment.name,
                            outcome=outcome,
                            usage=observation.usage if usage is None else usage,
                            error_code=error_code,
                            dispatched=observation.dispatched,
                        )
                    )
    except TimeoutError:
        raise UpstreamError(504, "upstream_timeout", "The upstream request timed out.") from None

    # A validated, nonempty pool always returns or raises on its last attempt.
    raise AssertionError("routing ended without a result")

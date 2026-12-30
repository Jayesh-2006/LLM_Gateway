"""Run ordered attempts with a committed reservation for each dispatch."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable

from httpx import AsyncBaseTransport

from ..config import Settings
from ..contracts import ChatRequest
from ..observability.metrics import GatewayMetrics
from ..storage.accounting import Accounting
from .adapter import AttemptObservation, UpstreamError, complete

logger = logging.getLogger("uvicorn.error")


async def complete_chat(
    *,
    settings: Settings,
    body: ChatRequest,
    accounting: Accounting,
    transport: AsyncBaseTransport,
    disconnected: Callable[[], Awaitable[bool]],
    metrics: GatewayMetrics | None = None,
) -> dict:
    pool = settings.resolve_alias(body.model, accounting.client_id)[:settings.max_attempts]
    if not pool:
        raise UpstreamError(404, "model_not_found", "The requested model alias is unknown.")

    loop = asyncio.get_running_loop()
    expires_at = loop.time() + settings.total_timeout_seconds
    deadline = asyncio.timeout_at(expires_at)
    fallback_reason = None
    try:
        async with deadline:
            for ordinal, deployment in enumerate(pool, start=1):
                if await disconnected():
                    raise UpstreamError(499, "client_cancelled", "The client disconnected.")
                attempt_id = f"{accounting.request_id}-{ordinal}"
                observation = AttemptObservation(
                    request_id=accounting.request_id, attempt_id=attempt_id, disconnected=disconnected,
                )
                price = settings.pricing.get(deployment.model)
                if deployment.live and not settings.hosted_enabled:
                    raise UpstreamError(503, "hosted_disabled", "Hosted requests are disabled.")
                if deployment.live and price is None:
                    raise UpstreamError(503, "budget_unpriceable", "The deployment has no configured price.")
                reservation = await accounting.reserve(deployment, price, body, attempt_id=attempt_id)
                outcome = "not_dispatched"
                error_code = "internal_error"
                try:
                    remaining = expires_at - loop.time()
                    if remaining <= 0:
                        raise TimeoutError
                    result = await complete(
                        deployment, body, timeout=min(settings.upstream_timeout_seconds, remaining),
                        transport=transport, observation=observation,
                        hosted_enabled=settings.hosted_enabled,
                    )
                    outcome = "success"
                    error_code = None
                    return result
                except UpstreamError as error:
                    outcome, error_code = error.outcome, error.code
                    if not error.fallback_eligible or ordinal == len(pool):
                        raise
                except ValueError:
                    error_code = "invalid_request"
                    raise UpstreamError(400, error_code, "Unsupported generation parameters.") from None
                except (asyncio.CancelledError, TimeoutError):
                    outcome = "ambiguous" if observation.dispatched else "not_dispatched"
                    timed_out = deadline.expired() or loop.time() >= expires_at
                    error_code = "upstream_timeout" if timed_out else "client_cancelled"
                    raise
                except Exception:
                    if observation.dispatched:
                        outcome = "ambiguous"
                    raise
                finally:
                    if error_code == "upstream_timeout":
                        logger.warning(json.dumps({
                            "event": "upstream_timeout", "request_id": accounting.request_id,
                            "attempt_id": attempt_id, "provider": deployment.provider,
                            **observation.timeout_details(),
                        }))
                    if metrics is not None and observation.dispatched:
                        metrics.record_attempt(
                            provider=deployment.provider, outcome=outcome, fallback_reason=fallback_reason,
                        )
                    # Settlement has its own database timeout. A failed commit leaves a durable hold.
                    settlement = asyncio.create_task(accounting.settle(
                        reservation, dispatched=observation.dispatched, usage=observation.usage,
                        outcome=outcome, error_code=error_code, priceable=observation.priceable,
                        confirmed_unbilled=(
                            outcome == "explicit_rejection" and not observation.usage_present
                            and observation.raw_status in deployment.unbilled_statuses
                        ),
                    ))
                    try:
                        receipt = await asyncio.shield(settlement)
                    except asyncio.CancelledError:
                        await asyncio.gather(settlement, return_exceptions=True)
                        raise
                    if metrics is not None and receipt is not None:
                        metrics.record_usage(receipt.usage, receipt.cost_picousd)
                fallback_reason = error_code
    except TimeoutError:
        raise UpstreamError(504, "upstream_timeout", "The upstream request timed out.") from None
    raise AssertionError("Routing ended without a result.")

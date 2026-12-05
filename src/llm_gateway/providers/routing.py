"""Try a compatible ordered deployment pool within one request's limits."""

import asyncio
from dataclasses import dataclass
from time import perf_counter
from typing import Literal

from httpx import AsyncBaseTransport
from opentelemetry.trace import SpanKind, get_current_span
from pydantic import ValidationError

from llm_gateway.storage.accounting import Accounting, BudgetError, UsageReceipt
from llm_gateway.providers.adapter import AttemptObservation, UpstreamError, complete
from llm_gateway.config import Deployment, Settings
from llm_gateway.contracts import ChatRequest, ChatResponse
from llm_gateway.observability.metrics import GatewayMetrics
from llm_gateway.observability.tracing import DISABLED_TRACING, GatewayTracing, log_event, span_outcome


@dataclass(frozen=True)
class AttemptRecord:
    request_id: str
    attempt_id: str
    deployment: str
    outcome: Literal["success", "explicit_rejection", "ambiguous", "not_dispatched"]
    usage: dict[str, int] | None
    error_code: str | None
    dispatched: bool


async def _settle_attempt(
    accounting: Accounting,
    reservation: str,
    record: AttemptRecord,
    *,
    confirmed_unbilled: bool,
    tracing: GatewayTracing,
    metrics: GatewayMetrics | None,
) -> None:
    def record_usage(receipt: UsageReceipt) -> None:
        if metrics is not None:
            metrics.record_usage(receipt.usage, receipt.cost_picousd)

    with tracing.span("gateway.usage.settle", attributes={"gateway.attempt_id": record.attempt_id}) as span:
        try:
            receipt = await accounting.settle(
                reservation,
                dispatched=record.dispatched,
                usage=record.usage,
                outcome=record.outcome,
                error_code=record.error_code,
                confirmed_unbilled=confirmed_unbilled,
                on_commit=record_usage if metrics is not None else None,
            )
        except BudgetError as error:
            span_outcome(span, "unavailable", error.code)
            raise
        except asyncio.CancelledError:
            span_outcome(span, "interrupted", "settlement_cancelled")
            raise
        if receipt is None:
            span_outcome(span, "already_settled")
            return
        span_outcome(span, receipt.state)


async def _run_attempt(
    *,
    deployment: Deployment,
    settings: Settings,
    body: ChatRequest,
    messages: list[dict[str, str]],
    request_id: str,
    attempt_id: str,
    disconnected: asyncio.Event,
    expires_at: float,
    attempts: list[AttemptRecord] | None,
    accounting: Accounting | None,
    tracing: GatewayTracing,
    metrics: GatewayMetrics | None,
    fallback_reason: str | None,
    transport: AsyncBaseTransport | None,
) -> ChatResponse:
    loop = asyncio.get_running_loop()
    total_timeout = asyncio.timeout_at(expires_at)
    observation = AttemptObservation(disconnected=disconnected)
    reservation = None
    outcome = "not_dispatched"
    error_code = None
    usage = None
    attempt_attrs = {"gateway.attempt_id": attempt_id}
    route_span = get_current_span()

    try:
        async with total_timeout:
            if expires_at <= loop.time():
                raise TimeoutError
            if accounting is not None:
                with tracing.span("gateway.budget.reserve", attributes=attempt_attrs) as span:
                    try:
                        reservation = await accounting.reserve(
                            deployment, settings.pricing.get(deployment.model), body, attempt_id=attempt_id,
                        )
                    except BudgetError as error:
                        outcome_label = "unavailable" if error.code == "accounting_unavailable" else "rejected"
                        span_outcome(span, outcome_label, error.code)
                        raise
                    except asyncio.CancelledError:
                        code = "upstream_timeout" if total_timeout.expired() else "client_cancelled"
                        span_outcome(span, "interrupted", code)
                        raise
                    span_outcome(span, "reserved")

            remaining = expires_at - loop.time()
            if remaining <= 0:
                raise TimeoutError

            provider = deployment.model.split("/", 1)[0]
            with tracing.span(
                "gateway.upstream.attempt",
                kind=SpanKind.CLIENT,
                attributes={
                    **attempt_attrs, "gateway.request_id": request_id,
                    "gateway.deployment": deployment.name, "gen_ai.provider.name": provider,
                },
            ) as span:
                started = perf_counter()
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
                        transport=transport,
                    )
                    payload["model"] = settings.model_alias
                    result = ChatResponse.model_validate(payload)
                    usage = result.usage.model_dump() if result.usage is not None else None
                    outcome = "success"
                    return result
                except UpstreamError as error:
                    outcome, error_code, usage = error.outcome, error.code, error.usage
                    raise
                except ValidationError:
                    outcome, error_code = "ambiguous", "invalid_upstream_response"
                    raise UpstreamError(
                        502, error_code, "Upstream returned an invalid completion.", usage=observation.usage,
                    ) from None
                except asyncio.CancelledError:
                    outcome = "ambiguous" if observation.dispatched else "not_dispatched"
                    error_code = "upstream_timeout" if total_timeout.expired() else "client_cancelled"
                    raise
                except Exception:
                    outcome = "ambiguous" if observation.dispatched else "not_dispatched"
                    error_code = "internal_error"
                    raise
                finally:
                    duration = perf_counter() - started
                    span_outcome(span, outcome, error_code)
                    span.set_attribute("gateway.dispatched", observation.dispatched)
                    if observation.raw_status is not None:
                        span.set_attribute("http.response.status_code", observation.raw_status)
                    if observation.dispatched and metrics is not None:
                        metrics.record_attempt(
                            provider=provider, outcome=outcome, duration=duration, fallback_reason=fallback_reason,
                        )
                    if observation.dispatched and fallback_reason is not None:
                        route_span.add_event("gateway.fallback", {
                            "gateway.reason": fallback_reason, "gateway.attempt_id": attempt_id,
                        })
                    log_event(
                        "gateway.attempt", request_id=request_id, attempt_id=attempt_id, deployment=deployment.name,
                        provider=provider, outcome=outcome, dispatched=observation.dispatched,
                        error_code=error_code, duration_ms=round(duration * 1000, 3),
                    )
    except TimeoutError:
        error_code = "upstream_timeout"
        raise UpstreamError(504, error_code, "The upstream request timed out.") from None
    finally:
        record = AttemptRecord(
            request_id, attempt_id, deployment.name, outcome, observation.usage if usage is None else usage,
            error_code, observation.dispatched,
        )
        if attempts is not None and (reservation is not None or accounting is None):
            attempts.append(record)
        if reservation is not None and accounting is not None:
            # A committed hold survives interruption. Give settlement its own DB deadline.
            settlement = asyncio.create_task(_settle_attempt(
                accounting, reservation, record,
                confirmed_unbilled=(
                    outcome == "explicit_rejection" and observation.raw_status in deployment.unbilled_statuses
                ),
                tracing=tracing, metrics=metrics,
            ))
            try:
                await asyncio.shield(settlement)
            except asyncio.CancelledError:
                await asyncio.gather(settlement, return_exceptions=True)
                raise


async def complete_chat(
    *,
    settings: Settings,
    body: ChatRequest,
    request_id: str,
    disconnected: asyncio.Event,
    attempts: list[AttemptRecord] | None = None,
    accounting: Accounting | None = None,
    tracing: GatewayTracing = DISABLED_TRACING,
    metrics: GatewayMetrics | None = None,
    transport: AsyncBaseTransport | None = None,
) -> ChatResponse:
    expires_at = asyncio.get_running_loop().time() + settings.total_timeout_seconds
    messages = [message.model_dump() for message in body.messages]
    pool = settings.deployment_pool[: settings.max_attempts]
    fallback_reason = None

    with tracing.span("gateway.route", attributes={"gateway.request_id": request_id}) as span:
        try:
            for ordinal, deployment in enumerate(pool, start=1):
                if ordinal > 1:
                    # Let the ASGI disconnect observer run before another dispatch.
                    await asyncio.sleep(0)
                if disconnected.is_set():
                    raise asyncio.CancelledError
                try:
                    result = await _run_attempt(
                        deployment=deployment, settings=settings, body=body, messages=messages,
                        request_id=request_id, attempt_id=f"{request_id}-{ordinal}", disconnected=disconnected,
                        expires_at=expires_at, attempts=attempts, accounting=accounting, tracing=tracing,
                        metrics=metrics, fallback_reason=fallback_reason, transport=transport,
                    )
                except UpstreamError as error:
                    if not error.fallback_eligible or ordinal == len(pool):
                        raise
                    fallback_reason = error.code
                    continue
                span_outcome(span, "success")
                return result
        except (BudgetError, UpstreamError) as error:
            span_outcome(span, "failure", error.code)
            raise
        except asyncio.CancelledError:
            span_outcome(span, "cancelled", "client_cancelled")
            raise
        except Exception:
            span_outcome(span, "failure", "internal_error")
            raise

    # A validated, nonempty pool always returns or raises on its last attempt.
    raise AssertionError("routing ended without a result")

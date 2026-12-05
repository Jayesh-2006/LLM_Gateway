"""Application-local OpenTelemetry spans and structured gateway logs."""

import json
import logging
import sys
from collections.abc import Sequence
from contextlib import AbstractContextManager
from typing import Literal

from opentelemetry.context import Context
from opentelemetry.metrics import NoOpMeterProvider
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.sampling import ALWAYS_ON, ParentBased
from opentelemetry.trace import NoOpTracer, Span, SpanKind, StatusCode, Tracer, get_current_span
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator
from opentelemetry.util.types import Attributes


_LOGGER = logging.getLogger("uvicorn.error.llm_gateway")
_PROPAGATOR = TraceContextTextMapPropagator()


def log_event(event: str, **safe_fields: str | int | float | bool | None) -> None:
    fields = {"event": event, **safe_fields}
    context = get_current_span().get_span_context()
    if context.is_valid:
        fields["trace_id"] = f"{context.trace_id:032x}"
    _LOGGER.info(json.dumps(fields, separators=(",", ":")))


class _SafeExporter(SpanExporter):
    """Keep exporter exceptions and their text out of the SDK's error logs."""

    def __init__(self, exporter: SpanExporter):
        self._exporter = exporter

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        try:
            result = self._exporter.export(spans)
        except Exception:
            result = SpanExportResult.FAILURE
        if result == SpanExportResult.FAILURE:
            _LOGGER.warning('{"event":"trace_export_failed"}')
        return result

    def shutdown(self) -> None:
        try:
            self._exporter.shutdown()
        except Exception:
            _LOGGER.warning('{"event":"trace_export_shutdown_failed"}')


class GatewayTracing:
    def __init__(self, mode: Literal["off", "console"] = "off", *, exporter: SpanExporter | None = None):
        self._provider: TracerProvider | None = None
        self._tracer: Tracer = NoOpTracer()
        if exporter is None and mode == "console":
            exporter = ConsoleSpanExporter(out=sys.stdout)
        if exporter is not None:
            self._provider = TracerProvider(
                resource=Resource({"service.name": "llm-gateway"}),
                sampler=ParentBased(ALWAYS_ON),
                shutdown_on_exit=False,
            )
            self._provider.add_span_processor(BatchSpanProcessor(
                _SafeExporter(exporter),
                max_queue_size=1024,
                max_export_batch_size=128,
                schedule_delay_millis=200,
                export_timeout_millis=2000,
                meter_provider=NoOpMeterProvider(),
            ))
            self._tracer = self._provider.get_tracer("llm_gateway")

    def span(
        self,
        name: str,
        *,
        kind: SpanKind = SpanKind.INTERNAL,
        context: Context | None = None,
        attributes: Attributes = None,
    ) -> AbstractContextManager[Span]:
        return self._tracer.start_as_current_span(
            name,
            kind=kind,
            context=context,
            attributes=attributes,
            record_exception=False,
            set_status_on_exception=False,
        )

    def force_flush(self, timeout_millis: int = 2000) -> bool:
        return self._provider is None or self._provider.force_flush(timeout_millis)

    def shutdown(self) -> None:
        if self._provider is not None:
            self._provider.shutdown()


DISABLED_TRACING = GatewayTracing()


def request_trace_context(traceparent: str | None) -> Context:
    if traceparent is None:
        return Context()
    return _PROPAGATOR.extract({"traceparent": traceparent}, context=Context())


def span_outcome(span: Span, outcome: str, error_code: str | None = None) -> None:
    span.set_attribute("gateway.outcome", outcome)
    if error_code is not None:
        span.set_attribute("error.type", error_code)
        span.set_status(StatusCode.ERROR)

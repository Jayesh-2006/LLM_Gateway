"""Prometheus measurements for one gateway application instance."""

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest


_ROUTES = {"chat", "health", "other"}
_PROVIDERS = {"groq", "gemini"}
_OUTCOMES = {"success", "explicit_rejection", "ambiguous", "not_dispatched"}
_FALLBACK_REASONS = {"upstream_rate_limited", "upstream_unavailable"}
_BUDGET_REJECTIONS = {"budget_exhausted": "exhausted", "budget_unpriceable": "unpriceable"}
_REQUEST_ERRORS = {
    "accounting_unavailable",
    "authentication_unavailable",
    "budget_exhausted",
    "budget_unpriceable",
    "client_cancelled",
    "client_rate_limited",
    "internal_error",
    "invalid_api_key",
    "invalid_request",
    "invalid_upstream_response",
    "model_not_found",
    "rate_limiter_unavailable",
    "upstream_connection_error",
    "upstream_error",
    "upstream_invalid_response",
    "upstream_rate_limited",
    "upstream_timeout",
    "upstream_unavailable",
}
_LATENCY_BUCKETS_SECONDS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 60, 120)


class GatewayMetrics:
    def __init__(self) -> None:
        self._registry = CollectorRegistry()
        self._requests = Counter(
            "llm_gateway_requests_total", "Completed gateway HTTP requests.",
            ("route", "status"), registry=self._registry,
        )
        self._request_duration = Histogram(
            "llm_gateway_request_duration_seconds", "Gateway request duration in seconds.",
            ("route",), registry=self._registry, buckets=_LATENCY_BUCKETS_SECONDS,
        )
        self._in_flight = Gauge(
            "llm_gateway_requests_in_flight", "Gateway requests currently in flight.",
            ("route",), registry=self._registry,
        )
        self._errors = Counter(
            "llm_gateway_request_errors_total", "Completed HTTP requests with an error status.",
            ("route", "code"), registry=self._registry,
        )
        self._upstream_attempts = Counter(
            "llm_gateway_upstream_attempts_total", "Upstream requests handed off to the transport.",
            ("provider", "outcome"), registry=self._registry,
        )
        self._upstream_duration = Histogram(
            "llm_gateway_upstream_duration_seconds", "Upstream attempt duration in seconds.",
            ("provider",), registry=self._registry, buckets=_LATENCY_BUCKETS_SECONDS,
        )
        self._fallbacks = Counter(
            "llm_gateway_fallbacks_total", "Fallback attempts dispatched after an eligible rejection.",
            ("reason",), registry=self._registry,
        )
        self._rate_limit_rejections = Counter(
            "llm_gateway_rate_limit_rejections_total", "Requests blocked by the client request rate limit.",
            registry=self._registry,
        )
        self._budget_rejections = Counter(
            "llm_gateway_budget_rejections_total", "Requests blocked at a client budget check.",
            ("reason",), registry=self._registry,
        )
        self._tokens = Counter(
            "llm_gateway_tokens_total", "Provider-reported tokens stored by usage accounting.",
            ("direction",), registry=self._registry,
        )
        self._recorded_cost = Counter(
            "llm_gateway_recorded_cost_usd_total", "Usage-derived cost recorded in US dollars.",
            registry=self._registry,
        )

    def exposition(self) -> bytes:
        return generate_latest(self._registry)

    def start_request(self, route: str) -> None:
        self._in_flight.labels(route if route in _ROUTES else "other").inc()

    def finish_request(self, route: str, status: int, duration: float, error_code: str | None) -> None:
        route = route if route in _ROUTES else "other"
        self._in_flight.labels(route).dec()
        self._requests.labels(route, str(status) if 100 <= status <= 599 else "other").inc()
        self._request_duration.labels(route).observe(duration)
        if status >= 400:
            self._errors.labels(route, error_code if error_code in _REQUEST_ERRORS else "http_error").inc()
        if error_code == "client_rate_limited":
            self._rate_limit_rejections.inc()
        if error_code in _BUDGET_REJECTIONS:
            self._budget_rejections.labels(_BUDGET_REJECTIONS[error_code]).inc()

    def record_attempt(self, *, provider: str, outcome: str, duration: float, fallback_reason: str | None) -> None:
        provider = provider if provider in _PROVIDERS else "other"
        outcome = outcome if outcome in _OUTCOMES else "other"
        self._upstream_attempts.labels(provider, outcome).inc()
        self._upstream_duration.labels(provider).observe(duration)
        if fallback_reason in _FALLBACK_REASONS:
            self._fallbacks.labels(fallback_reason).inc()

    def record_usage(self, usage: dict[str, int] | None, cost_picousd: int | None) -> None:
        if usage is not None:
            self._tokens.labels("input").inc(usage["prompt_tokens"])
            self._tokens.labels("output").inc(usage["completion_tokens"])
            self._tokens.labels("total").inc(usage["total_tokens"])
        if cost_picousd is not None:
            self._recorded_cost.inc(cost_picousd / 10**12)

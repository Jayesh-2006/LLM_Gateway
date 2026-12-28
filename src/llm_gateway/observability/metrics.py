"""Prometheus measurements for one gateway application instance."""

from prometheus_client import CollectorRegistry, Counter, Gauge


_PROVIDERS = {"groq", "gemini", "anthropic", "openai", "mistral"}
_OUTCOMES = {"success", "explicit_rejection", "ambiguous", "not_dispatched"}
_FALLBACK_REASONS = {"upstream_rate_limited", "upstream_unavailable"}
_BUDGET_REJECTIONS = {"budget_exhausted": "exhausted", "budget_unpriceable": "unpriceable"}


class GatewayMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self._upstream_attempts = Counter(
            "llm_gateway_upstream_attempts_total", "Upstream requests handed off to the transport.",
            ("provider", "outcome"), registry=self.registry,
        )
        self._fallbacks = Counter(
            "llm_gateway_fallbacks_total", "Fallback attempts dispatched after an eligible rejection.",
            ("reason",), registry=self.registry,
        )
        self._rate_limit_rejections = Counter(
            "llm_gateway_rate_limit_rejections_total", "Requests blocked by the client request rate limit.",
            registry=self.registry,
        )
        self._budget_rejections = Counter(
            "llm_gateway_budget_rejections_total", "Requests blocked at a client budget check.",
            ("reason",), registry=self.registry,
        )
        self._tokens = Counter(
            "llm_gateway_tokens_total", "Provider-reported tokens stored by usage accounting.",
            ("direction",), registry=self.registry,
        )
        self._recorded_cost = Counter(
            "llm_gateway_recorded_cost_usd_total", "Usage-derived cost recorded in US dollars.",
            registry=self.registry,
        )

        self.holds = Gauge(
            "llm_gateway_unresolved_holds", "Pending and unresolved reservations in PostgreSQL.",
            registry=self.registry,
        )

    def record_rejection(self, error_code: str) -> None:
        if error_code == "client_rate_limited":
            self._rate_limit_rejections.inc()
        if error_code in _BUDGET_REJECTIONS:
            self._budget_rejections.labels(_BUDGET_REJECTIONS[error_code]).inc()

    def record_attempt(self, *, provider: str, outcome: str, fallback_reason: str | None) -> None:
        provider = provider if provider in _PROVIDERS else "other"
        outcome = outcome if outcome in _OUTCOMES else "other"
        self._upstream_attempts.labels(provider, outcome).inc()
        if fallback_reason in _FALLBACK_REASONS:
            self._fallbacks.labels(fallback_reason).inc()

    def record_usage(self, usage: dict[str, int] | None, cost_picousd: int | None) -> None:
        if usage is not None:
            self._tokens.labels("input").inc(usage["prompt_tokens"])
            self._tokens.labels("output").inc(usage["completion_tokens"])
            self._tokens.labels("total").inc(usage["total_tokens"])
        if cost_picousd is not None:
            self._recorded_cost.inc(cost_picousd / 10**12)

import json
import logging

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI
from opentelemetry.sdk.trace.export import SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from prometheus_client import CONTENT_TYPE_LATEST
from prometheus_client.parser import text_string_to_metric_families

from llm_gateway.main import create_app
from llm_gateway.observability.metrics import GatewayMetrics
from mock_upstream import MOCK_CONTENT, RAW_UPSTREAM_SECRET, mock_upstream
from test_auth import CHAT_PATH, admin_command, bearer
from test_budget import (
    CHAT_WITH_CAP,
    OUTPUT_ONLY_PRICE,
    TWO_OUTPUT_TOKENS_USD,
    _client,
    _configure,
    _deployment,
    _issue_key,
    budget_env,  # noqa: F401
    redis_url,  # noqa: F401
)
from test_chat_http import serve_gateway
from test_fallback_http import GEMINI, GROQ


LOG_NAME = "uvicorn.error.llm_gateway"


def _samples(body):
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(body)
        for sample in family.samples
    }


def _sample(samples, name, **labels):
    return samples.get((f"llm_gateway_{name}", tuple(sorted(labels.items()))))


def _scrape(client, url="/metrics"):
    response = client.get(url)
    assert response.status_code == 200
    assert response.headers["content-type"] == CONTENT_TYPE_LATEST
    return response.text, _samples(response.text)


def test_metrics_exposition_and_registry_are_local_to_each_app(monkeypatch):
    monkeypatch.setenv("LLM_GATEWAY_TRACE_EXPORTER", "off")
    with TestClient(create_app()) as first, TestClient(create_app()) as second:
        assert first.get("/health").json() == {"status": "ok"}
        first_body, first_samples = _scrape(first)
        _, second_samples = _scrape(second)
        assert _scrape(first)[1] == first_samples

    assert "# TYPE llm_gateway_request_duration_seconds histogram" in first_body
    assert "# TYPE llm_gateway_requests_in_flight gauge" in first_body
    assert "# TYPE llm_gateway_requests_total counter" in first_body
    assert _sample(first_samples, "requests_total", route="health", status="200") == 1
    assert _sample(first_samples, "requests_in_flight", route="health") == 0
    assert _sample(first_samples, "request_duration_seconds_count", route="health") == 1
    assert _sample(first_samples, "request_duration_seconds_bucket", route="health", le="+Inf") == 1
    assert _sample(second_samples, "requests_total", route="health", status="200") in (None, 0)


def test_in_flight_gauge_and_label_bounds():
    private_value = "membership-987-secret"
    metrics = GatewayMetrics()
    metrics.start_request(private_value)
    assert _sample(_samples(metrics.exposition().decode()), "requests_in_flight", route="other") == 1
    metrics.finish_request(private_value, 999, 0.02, private_value)
    metrics.record_attempt(provider=private_value, outcome=private_value, duration=0.02, fallback_reason=private_value)
    body = metrics.exposition().decode()
    samples = _samples(body)
    assert private_value not in body
    assert _sample(samples, "requests_total", route="other", status="other") == 1
    assert _sample(samples, "request_errors_total", route="other", code="http_error") == 1
    assert _sample(samples, "upstream_attempts_total", provider="other", outcome="other") == 1
    assert _sample(samples, "requests_in_flight", route="other") == 0


def test_fallback_telemetry_correlates_request_attempts_and_committed_usage(budget_env, capsys, caplog):
    _, key = _client(capsys, TWO_OUTPUT_TOKENS_USD)
    exporter = InMemorySpanExporter()
    caplog.set_level(logging.INFO, logger=LOG_NAME)
    trace_id = "0123456789abcdef0123456789abcdef"
    parent_id = "0123456789abcdef"
    prompt = "private-chat-telemetry-fixture"
    baggage = "private-baggage-fixture"
    query_value = "private-query-fixture"
    client_value = "private-arbitrary-client-header"
    with mock_upstream() as upstream:
        _configure(
            budget_env,
            _deployment(upstream, "unavailable", unbilled_statuses=(503,)),
            _deployment(upstream, "success", model=GEMINI, name="backup"),
            pricing={GROQ: OUTPUT_ONLY_PRICE, GEMINI: OUTPUT_ONLY_PRICE},
        )
        with serve_gateway(create_app(trace_exporter=exporter)) as url, OpenAI(
            base_url=url, api_key=key, max_retries=0, timeout=20,
        ) as sdk, httpx.Client(trust_env=False) as scraper:
            completed = sdk.chat.completions.create(
                **{**CHAT_WITH_CAP, "messages": [{"role": "user", "content": prompt}]},
                extra_headers={
                    "traceparent": f"00-{trace_id}-{parent_id}-01",
                    "baggage": f"fixture={baggage}",
                    "tracestate": f"fixture={baggage}",
                    "x-fixture-private": client_value,
                },
                extra_query={"fixture": query_value},
            )
            assert completed.usage.total_tokens == 7
            assert completed.choices[0].message.content == MOCK_CONTENT
            metrics, samples = _scrape(scraper, f"{url.removesuffix('/v1')}/metrics")
        assert [post.case for post in upstream.posts()] == ["unavailable", "success"]
        assert {post.request_id for post in upstream.posts()} == {completed._request_id}
        attempt_ids = {post.attempt_id for post in upstream.posts()}

    assert _sample(samples, "requests_total", route="chat", status="200") == 1
    assert _sample(samples, "request_duration_seconds_count", route="chat") == 1
    assert _sample(samples, "upstream_attempts_total", provider="groq", outcome="explicit_rejection") == 1
    assert _sample(samples, "upstream_attempts_total", provider="gemini", outcome="success") == 1
    assert _sample(samples, "upstream_duration_seconds_count", provider="groq") == 1
    assert _sample(samples, "upstream_duration_seconds_count", provider="gemini") == 1
    assert _sample(samples, "fallbacks_total", reason="upstream_unavailable") == 1
    for direction, tokens in (("input", 5), ("output", 2), ("total", 7)):
        assert _sample(samples, "tokens_total", direction=direction) == tokens
    assert _sample(samples, "recorded_cost_usd_total") == pytest.approx(0.000002)

    spans = exporter.get_finished_spans()
    assert {item.context.trace_id for item in spans} == {int(trace_id, 16)}
    server, = (item for item in spans if item.kind == SpanKind.SERVER)
    assert server.name == "POST /v1/chat/completions"
    assert server.parent.is_remote and server.parent.span_id == int(parent_id, 16)
    assert server.attributes["gateway.request_id"] == completed._request_id
    server_children = [item for item in spans if item.parent and item.parent.span_id == server.context.span_id]
    assert {item.name for item in server_children} >= {"gateway.authenticate", "gateway.rate_limit", "gateway.route"}
    route, = (item for item in server_children if item.name == "gateway.route")
    assert "gateway.fallback" in {event.name for event in route.events}
    child_spans = [item for item in spans if item.parent and item.parent.span_id == route.context.span_id]
    assert [item.name for item in child_spans].count("gateway.budget.reserve") == 2
    assert [item.name for item in child_spans].count("gateway.usage.settle") == 2
    attempts = [item for item in child_spans if item.kind == SpanKind.CLIENT]
    assert len(attempts) == 2 and {item.name for item in attempts} == {"gateway.upstream.attempt"}
    assert {item.attributes["gateway.attempt_id"] for item in attempts} == attempt_ids

    messages = [json.loads(item.getMessage()) for item in caplog.records if item.name == LOG_NAME]
    assert {message.get("attempt_id") for message in messages}.issuperset(attempt_ids)
    assert {message.get("request_id") for message in messages}.issuperset({completed._request_id})
    trace_details = "\n".join(item.to_json() for item in spans)
    for private in (key, prompt, baggage, query_value, client_value, MOCK_CONTENT, RAW_UPSTREAM_SECRET):
        assert private not in metrics + trace_details + caplog.text
    assert completed._request_id not in metrics
    assert not any(attempt_id in metrics for attempt_id in attempt_ids)


def test_http_and_upstream_failure_metrics_exclude_user_labels(budget_env, capsys):
    _, key = _client(capsys)
    exporter = InMemorySpanExporter()
    private_alias = "untrusted-model-label-fixture"
    private_path = "/untrusted-route-label-fixture"
    with mock_upstream() as upstream:
        _configure(budget_env, _deployment(upstream, "server-error"), pricing={GROQ: OUTPUT_ONLY_PRICE})
        with TestClient(create_app(trace_exporter=exporter)) as http:
            assert http.post(CHAT_PATH, json=CHAT_WITH_CAP).status_code == 401
            assert http.get(private_path).status_code == 404
            assert http.post(CHAT_PATH, headers=bearer(key), json={**CHAT_WITH_CAP, "model": private_alias}).status_code == 404
            failed = http.post(CHAT_PATH, headers=bearer(key), json=CHAT_WITH_CAP)
            assert failed.status_code == 502
            assert failed.json()["error"]["code"] == "upstream_error"
            metrics, samples = _scrape(http)
        assert upstream.count("server-error") == 1

    assert _sample(samples, "requests_total", route="chat", status="401") == 1
    assert _sample(samples, "request_errors_total", route="chat", code="invalid_api_key") == 1
    assert _sample(samples, "requests_total", route="other", status="404") == 1
    assert _sample(samples, "request_errors_total", route="chat", code="model_not_found") == 1
    assert _sample(samples, "requests_total", route="chat", status="502") == 1
    assert _sample(samples, "request_errors_total", route="chat", code="upstream_error") == 1
    assert _sample(samples, "upstream_attempts_total", provider="groq", outcome="ambiguous") == 1
    assert _sample(samples, "recorded_cost_usd_total") == 0
    assert _sample(samples, "tokens_total", direction="total") in (None, 0)
    spans = exporter.get_finished_spans()
    attempt, = (item for item in spans if item.name == "gateway.upstream.attempt")
    assert attempt.status.status_code == StatusCode.ERROR
    assert attempt.attributes["error.type"] == "upstream_error"
    assert attempt.attributes["gateway.request_id"] == failed.headers["x-request-id"]
    auth_failures = [item for item in spans if item.name == "gateway.authenticate" and item.status.status_code == StatusCode.ERROR]
    assert len(auth_failures) == 1 and auth_failures[0].attributes["error.type"] == "invalid_api_key"
    assert private_alias not in metrics and private_path not in metrics
    assert not any(private_alias in item.to_json() or private_path in item.to_json() for item in spans)


def test_rate_and_budget_rejection_metrics_record_only_the_admitted_attempt(budget_env, capsys):
    limited = admin_command(capsys, "create-client", "Observability rate fixture", "--rpm", 1, "--burst", 1)
    rate_key = _issue_key(capsys, limited["client_id"])
    _, budget_key = _client(capsys, "0")
    exporter = InMemorySpanExporter()
    with mock_upstream() as upstream:
        _configure(budget_env, _deployment(upstream, "success"), pricing={GROQ: OUTPUT_ONLY_PRICE})
        with TestClient(create_app(trace_exporter=exporter)) as http:
            assert http.post(CHAT_PATH, headers=bearer(rate_key), json=CHAT_WITH_CAP).status_code == 200
            rejected = http.post(CHAT_PATH, headers=bearer(rate_key), json=CHAT_WITH_CAP)
            assert rejected.status_code == 429 and "retry-after" in rejected.headers
            capped = http.post(CHAT_PATH, headers=bearer(budget_key), json=CHAT_WITH_CAP)
            assert capped.status_code == 429 and capped.json()["error"]["code"] == "budget_exhausted"
            _, samples = _scrape(http)
        assert upstream.count("success") == 1

    assert _sample(samples, "requests_total", route="chat", status="429") == 2
    assert _sample(samples, "request_errors_total", route="chat", code="client_rate_limited") == 1
    assert _sample(samples, "request_errors_total", route="chat", code="budget_exhausted") == 1
    assert _sample(samples, "rate_limit_rejections_total") == 1
    assert _sample(samples, "budget_rejections_total", reason="exhausted") == 1
    assert _sample(samples, "upstream_attempts_total", provider="groq", outcome="success") == 1
    spans = exporter.get_finished_spans()
    for span_name, code in (("gateway.rate_limit", "client_rate_limited"), ("gateway.budget.reserve", "budget_exhausted")):
        blocked, = (item for item in spans if item.name == span_name and item.attributes.get("error.type") == code)
        assert blocked.status.status_code == StatusCode.ERROR


@pytest.mark.parametrize("mode", ["off", "console"])
def test_configured_console_export_is_opt_in(mode, monkeypatch, capsys):
    monkeypatch.setenv("LLM_GATEWAY_TRACE_EXPORTER", mode)
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
    output = capsys.readouterr().out.strip()
    if mode == "console":
        span = json.loads(output)
        assert span["name"] == "GET /health"
        assert span["kind"] == "SpanKind.SERVER"
    else:
        assert output == ""


def test_failing_trace_exporter_does_not_break_http(monkeypatch, caplog):
    monkeypatch.setenv("LLM_GATEWAY_TRACE_EXPORTER", "off")
    caplog.set_level(logging.WARNING, logger=LOG_NAME)
    private_export_error = "private-export-failure-fixture"

    class FailingExporter(SpanExporter):
        def export(self, _spans):
            raise RuntimeError(private_export_error)

    with TestClient(create_app(trace_exporter=FailingExporter())) as client:
        assert client.get("/health").json() == {"status": "ok"}
        _, samples = _scrape(client)
    assert _sample(samples, "requests_total", route="health", status="200") == 1
    assert private_export_error not in caplog.text
    assert any(
        json.loads(record.getMessage()).get("event") == "trace_export_failed"
        for record in caplog.records if record.name == LOG_NAME
    )

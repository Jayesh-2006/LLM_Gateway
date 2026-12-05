import asyncio
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import event, text
from sqlalchemy.orm import Session

from llm_gateway.main import create_app
from llm_gateway.storage.models import UsageAttempt
from mock_upstream import mock_upstream
from test_auth import admin_command, bearer
from test_budget import (
    CHAT_WITH_CAP,
    OUTPUT_ONLY_PRICE,
    TWO_OUTPUT_TOKENS_USD,
    _assert_rejection,
    _attempts,
    _client,
    _configure,
    _deployment,
    _issue_key,
    _usage,
    budget_env,  # noqa: F401
    redis_url,  # noqa: F401
)
from test_chat_http import serve_gateway
from test_fallback_http import GEMINI, GROQ, assert_attempts
from test_observability import _sample, _scrape


def test_concurrent_chat_rate_limit_shares_a_bucket_without_blocking_other_clients(budget_env, capsys):
    client_id, other_id = [
        admin_command(capsys, "create-client", f"Concurrent chat {uuid4().hex}", "--rpm", 1, "--burst", 1)["client_id"]
        for _ in range(2)
    ]
    key, second_key, other_key = [_issue_key(capsys, owner) for owner in (client_id, client_id, other_id)]

    async def burst(base_url):
        async with httpx.AsyncClient(trust_env=False, timeout=20) as http:
            return await asyncio.gather(*(
                http.post(f"{base_url}/chat/completions", headers=bearer(api_key), json=CHAT_WITH_CAP)
                for api_key in [key, second_key] * 4 + [other_key]
            ))

    with mock_upstream() as upstream:
        _configure(
            budget_env,
            _deployment(upstream, "success"),
            _deployment(upstream, "throttle", model=GEMINI, name="backup"),
            pricing={GROQ: OUTPUT_ONLY_PRICE, GEMINI: OUTPUT_ONLY_PRICE},
        )
        with serve_gateway(create_app()) as base_url:
            *shared, isolated = asyncio.run(burst(base_url))
        posts = upstream.posts()

    admitted, = (response for response in shared if response.status_code == 200)
    assert isolated.status_code == 200
    assert len(posts) == 2
    for response, owner in ((admitted, client_id), (isolated, other_id)):
        request_id = response.headers["x-request-id"]
        assert_attempts([post for post in posts if post.request_id == request_id], request_id, "success")
        attempt, = _attempts(request_id)
        assert attempt.client_id == owner and attempt.state == "recorded"
        assert _usage(attempt) == (5, 2, 7)
        assert attempt.cost_picousd == 2_000_000

    for response in shared:
        if response is admitted:
            continue
        _assert_rejection(response, "client_rate_limited")
        assert 0 < int(response.headers["retry-after"]) <= 60
        assert _attempts(response.headers["x-request-id"]) == []


def test_exhausted_pool_releases_both_holds_and_records_upstream_rejection(budget_env, capsys):
    _, key = _client(capsys, TWO_OUTPUT_TOKENS_USD)
    with mock_upstream() as upstream:
        _configure(
            budget_env,
            _deployment(upstream, "unavailable", unbilled_statuses=(503,)),
            _deployment(upstream, "throttle", model=GEMINI, name="backup", unbilled_statuses=(429,)),
            pricing={GROQ: OUTPUT_ONLY_PRICE, GEMINI: OUTPUT_ONLY_PRICE},
        )
        with serve_gateway(create_app()) as base_url, httpx.Client(trust_env=False, timeout=20) as http:
            response = http.post(f"{base_url}/chat/completions", headers=bearer(key), json=CHAT_WITH_CAP)
            _, samples = _scrape(http, f"{base_url.removesuffix('/v1')}/metrics")
        request_id = response.headers["x-request-id"]
        assert_attempts(upstream.posts(), request_id, "unavailable", "throttle")

    _assert_rejection(response, "upstream_rate_limited")
    assert "retry-after" not in response.headers
    primary, backup = _attempts(request_id)
    assert [primary.model, backup.model] == [GROQ, GEMINI]
    for attempt in (primary, backup):
        assert attempt.dispatched and attempt.outcome == "explicit_rejection"
        assert attempt.state == "released" and attempt.cost_picousd == 0
        assert _usage(attempt) == (None, None, None)

    assert _sample(samples, "requests_total", route="chat", status="429") == 1
    assert _sample(samples, "request_errors_total", route="chat", code="upstream_rate_limited") == 1
    assert _sample(samples, "fallbacks_total", reason="upstream_unavailable") == 1
    assert _sample(samples, "rate_limit_rejections_total") == 0
    assert _sample(samples, "recorded_cost_usd_total") == 0


def test_commit_after_settlement_deadline_still_records_usage_metrics(budget_env, capsys):
    _, key = _client(capsys, TWO_OUTPUT_TOKENS_USD)

    def delay_usage_commit(session):
        if any(isinstance(row, UsageAttempt) and row.state == "recorded" for row in session.dirty):
            session.connection().execute(text("SELECT pg_sleep(5.2)"))

    event.listen(Session, "before_commit", delay_usage_commit)
    try:
        with mock_upstream() as upstream:
            _configure(
                budget_env, _deployment(upstream, "success"),
                pricing={GROQ: OUTPUT_ONLY_PRICE},
            )
            with serve_gateway(create_app()) as base_url, httpx.Client(trust_env=False, timeout=20) as http:
                response = http.post(f"{base_url}/chat/completions", headers=bearer(key), json=CHAT_WITH_CAP)
                _, samples = _scrape(http, f"{base_url.removesuffix('/v1')}/metrics")
        assert upstream.count("success") == 1
    finally:
        event.remove(Session, "before_commit", delay_usage_commit)

    _assert_rejection(response, "accounting_unavailable", status=503)
    attempt, = _attempts(response.headers["x-request-id"])
    assert attempt.state == "recorded" and attempt.cost_picousd == 2_000_000
    assert _usage(attempt) == (5, 2, 7)
    assert _sample(samples, "request_errors_total", route="chat", code="accounting_unavailable") == 1
    assert _sample(samples, "tokens_total", direction="input") == 5
    assert _sample(samples, "tokens_total", direction="output") == 2
    assert _sample(samples, "recorded_cost_usd_total") == 0.000002


@pytest.mark.parametrize(
    ("deadline", "commit_delay", "status", "error_code"),
    [
        (20, 5.2, 503, "accounting_unavailable"),
        (2, 2.2, 504, "upstream_timeout"),
    ],
    ids=["accounting-deadline", "route-deadline"],
)
def test_committed_reservation_is_released_before_dispatch_after_deadline(
    budget_env, capsys, deadline, commit_delay, status, error_code,
):
    _, key = _client(capsys, TWO_OUTPUT_TOKENS_USD)
    budget_env.setenv("LLM_GATEWAY_TOTAL_TIMEOUT_SECONDS", str(deadline))
    delayed = False

    def delay_reservation_commit(session):
        nonlocal delayed
        if not delayed and any(
            isinstance(row, UsageAttempt) and row.state == "pending"
            for row in (*session.new, *session.identity_map.values())
        ):
            delayed = True
            session.connection().execute(text("SELECT pg_sleep(:delay)"), {"delay": commit_delay})

    with mock_upstream() as upstream:
        _configure(budget_env, _deployment(upstream, "success"), pricing={GROQ: OUTPUT_ONLY_PRICE})
        with serve_gateway(create_app()) as base_url, httpx.Client(trust_env=False, timeout=20) as http:
            event.listen(Session, "before_commit", delay_reservation_commit)
            try:
                interrupted = http.post(f"{base_url}/chat/completions", headers=bearer(key), json=CHAT_WITH_CAP)
            finally:
                event.remove(Session, "before_commit", delay_reservation_commit)

            assert delayed
            _assert_rejection(interrupted, error_code, status=status)
            assert upstream.count("success") == 0
            released, = _attempts(interrupted.headers["x-request-id"])
            assert released.state == "released" and released.cost_picousd == 0
            assert released.dispatched is False and released.outcome == "not_dispatched"
            assert _usage(released) == (None, None, None)

            completed = http.post(f"{base_url}/chat/completions", headers=bearer(key), json=CHAT_WITH_CAP)
            assert completed.status_code == 200
            assert upstream.count("success") == 1

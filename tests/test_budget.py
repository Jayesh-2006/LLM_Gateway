import asyncio
import json
from datetime import date
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI, RateLimitError
from sqlalchemy import select, text

from llm_gateway.storage import accounting as usage_accounting
from llm_gateway.config import Deployment, Pricing, Settings
from llm_gateway.contracts import ChatRequest
from llm_gateway.storage.database import create_database_engine, create_session_factory
from llm_gateway.main import create_app
from llm_gateway.storage.models import UsageAttempt
from mock_upstream import RAW_UPSTREAM_SECRET, mock_upstream
from test_auth import CHAT_PATH, admin_command, bearer
from test_chat_http import CHAT, serve_gateway
from test_fallback_http import GEMINI, GROQ
from test_rate_limit import redis_url  # noqa: F401


CHAT_WITH_CAP = {**CHAT, "max_tokens": 2}
OUTPUT_ONLY_PRICE = {"input_microusd_per_million": 0, "output_microusd_per_million": 1_000_000}
TWO_OUTPUT_TOKENS_USD = "0.000002"


@pytest.fixture
def budget_env(postgres_settings, redis_url, monkeypatch):
    monkeypatch.setenv("LLM_GATEWAY_MODEL_ALIAS", CHAT["model"])
    monkeypatch.setenv("LLM_GATEWAY_MAX_ATTEMPTS", "2")
    monkeypatch.setenv("LLM_GATEWAY_TOTAL_TIMEOUT_SECONDS", "20")
    return monkeypatch


def _client(capsys, monthly_usd=None):
    client_id = admin_command(capsys, "create-client", f"Budget integration {uuid4().hex}")["client_id"]
    if monthly_usd is not None:
        admin_command(capsys, "set-budget", client_id, "--monthly-usd", monthly_usd)
    return client_id, _issue_key(capsys, client_id)


def _issue_key(capsys, client_id):
    return admin_command(capsys, "issue-key", client_id)["api_key"]


def _deployment(upstream, case, *, model=GROQ, name="primary", unbilled_statuses=()):
    return {
        "name": name, "model": model, "base_url": upstream.base_url(case),
        "unbilled_statuses": list(unbilled_statuses),
    }


def _configure(env, *deployments, pricing, timeout=10):
    env.setenv("LLM_GATEWAY_DEPLOYMENTS", json.dumps(deployments))
    env.setenv("LLM_GATEWAY_PRICING", json.dumps(pricing))
    env.setenv("LLM_GATEWAY_UPSTREAM_TIMEOUT_SECONDS", str(timeout))


def _attempts(request_id):
    async def read():
        engine = create_database_engine(Settings())
        try:
            async with create_session_factory(engine)() as session:
                rows = await session.scalars(
                    select(UsageAttempt)
                    .where(UsageAttempt.request_id == request_id)
                    .order_by(UsageAttempt.attempt_id)
                )
                return list(rows)
        finally:
            await engine.dispose()

    return asyncio.run(read())


def _usage(row):
    return row.input_tokens, row.output_tokens, row.total_tokens


def _assert_rejection(response, code, status=429):
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def test_budget_is_shared_by_client_keys_and_cost_is_exact_over_sdk(budget_env, capsys):
    price = {"input_microusd_per_million": 123_457, "output_microusd_per_million": 654_321}
    client_id, key = _client(capsys, "0.000007")
    another_key = _issue_key(capsys, client_id)
    other_id, other_key = _client(capsys, "0.000007")
    with mock_upstream() as upstream:
        _configure(budget_env, _deployment(upstream, "success"), pricing={GROQ: price})
        with serve_gateway(create_app()) as url, OpenAI(
            base_url=url, api_key=key, max_retries=0, timeout=20,
        ) as sdk:
            completed = sdk.chat.completions.create(**CHAT_WITH_CAP)
            assert completed.usage.total_tokens == 7
            with pytest.raises(RateLimitError) as rejected:
                sdk.with_options(api_key=another_key).chat.completions.create(**CHAT_WITH_CAP)
            _assert_rejection(rejected.value.response, "budget_exhausted")
            assert upstream.count("success") == 1
            other = sdk.with_options(api_key=other_key).chat.completions.create(**CHAT_WITH_CAP)
        assert upstream.count("success") == 2

    first, = _attempts(completed._request_id)
    second, = _attempts(other._request_id)
    assert first.client_id == client_id and second.client_id == other_id
    assert first.state == second.state == "recorded"
    assert _usage(first) == _usage(second) == (5, 2, 7)
    assert first.cost_picousd == second.cost_picousd == 1_925_927
    assert _attempts(rejected.value.response.headers["x-request-id"]) == []


@pytest.mark.parametrize("known_unbilled", [False, True])
def test_fallback_accounts_for_unknown_and_confirmed_unbilled_primary(
    budget_env, capsys, known_unbilled,
):
    _, key = _client(capsys, TWO_OUTPUT_TOKENS_USD)
    with mock_upstream() as upstream:
        _configure(
            budget_env,
            _deployment(upstream, "unavailable", unbilled_statuses=(503,) if known_unbilled else ()),
            _deployment(upstream, "success", model=GEMINI, name="backup"),
            pricing={GROQ: OUTPUT_ONLY_PRICE, GEMINI: OUTPUT_ONLY_PRICE},
        )
        with TestClient(create_app()) as http:
            response = http.post(CHAT_PATH, headers=bearer(key), json=CHAT_WITH_CAP)
        rows = _attempts(response.headers["x-request-id"])
        first = rows[0]
        assert first.outcome == "explicit_rejection" and first.dispatched
        assert _usage(first) == (None, None, None)
        assert first.reserved_picousd == 2_000_000
        if known_unbilled:
            assert response.status_code == 200
            assert [post.case for post in upstream.posts()] == ["unavailable", "success"]
            assert [row.state for row in rows] == ["released", "recorded"]
            assert first.cost_picousd == 0
            assert _usage(rows[1]) == (5, 2, 7) and rows[1].cost_picousd == 2_000_000
        else:
            _assert_rejection(response, "budget_exhausted")
            assert [post.case for post in upstream.posts()] == ["unavailable"]
            assert [row.state for row in rows] == ["unresolved"]
            assert first.cost_picousd is None


def test_overlapping_requests_cannot_spend_the_same_budget(budget_env, capsys):
    client_id, key = _client(capsys, TWO_OUTPUT_TOKENS_USD)
    another_key = _issue_key(capsys, client_id)

    async def send_requests(url, upstream):
        async with httpx.AsyncClient(trust_env=False, timeout=20) as http:
            tasks = [
                asyncio.create_task(http.post(f"{url}/chat/completions", headers=bearer(api_key), json=CHAT_WITH_CAP))
                for api_key in (key, another_key, key, another_key, key, another_key, key)
            ]
            try:
                assert await asyncio.to_thread(upstream.wait_for_request, "timeout")
                done, remaining = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                assert remaining, "a dispatched attempt should still hold its reservation"
                assert all(task.result().status_code == 429 for task in done)
                return await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    with mock_upstream() as upstream:
        _configure(budget_env, _deployment(upstream, "timeout"), pricing={GROQ: OUTPUT_ONLY_PRICE}, timeout=5)
        with serve_gateway(create_app()) as url:
            responses = asyncio.run(send_requests(url, upstream))
        assert len(upstream.posts()) == 1
    timed_out, = (response for response in responses if response.status_code == 504)
    for response in responses:
        if response is timed_out:
            continue
        _assert_rejection(response, "budget_exhausted")
        assert _attempts(response.headers["x-request-id"]) == []
    attempt, = _attempts(timed_out.headers["x-request-id"])
    assert attempt.dispatched and attempt.outcome == "ambiguous" and attempt.state == "unresolved"
    assert attempt.reserved_picousd == 2_000_000 and attempt.cost_picousd is None
    assert _usage(attempt) == (None, None, None)


def test_reported_usage_is_charged_before_fallback_even_on_configured_unbilled_status(budget_env, capsys):
    client_id, key = _client(capsys, "0.000004")
    with mock_upstream() as upstream:
        _configure(
            budget_env,
            _deployment(upstream, "unavailable-with-usage", unbilled_statuses=(503,)),
            _deployment(upstream, "success", model=GEMINI, name="backup"),
            pricing={GROQ: OUTPUT_ONLY_PRICE, GEMINI: OUTPUT_ONLY_PRICE},
        )
        with TestClient(create_app()) as http:
            completed = http.post(CHAT_PATH, headers=bearer(key), json=CHAT_WITH_CAP)
            assert completed.status_code == 200 and completed.json()["usage"]["total_tokens"] == 7
            rejected = http.post(CHAT_PATH, headers=bearer(key), json=CHAT_WITH_CAP)
            _assert_rejection(rejected, "budget_exhausted")
        assert [post.case for post in upstream.posts()] == ["unavailable-with-usage", "success"]

    first, second = _attempts(completed.headers["x-request-id"])
    assert first.outcome == "explicit_rejection" and second.outcome == "success"
    assert first.state == second.state == "recorded"
    assert _usage(first) == _usage(second) == (5, 2, 7)
    assert first.cost_picousd == second.cost_picousd == 2_000_000
    monthly = admin_command(capsys, "usage", client_id)
    assert monthly["recorded_cost_picousd"] == 4_000_000
    assert (monthly["input_tokens"], monthly["output_tokens"], monthly["total_tokens"]) == (10, 4, 14)


def test_fallback_still_runs_when_an_error_response_body_hangs(budget_env, capsys):
    _, key = _client(capsys, TWO_OUTPUT_TOKENS_USD)
    with mock_upstream() as upstream:
        _configure(
            budget_env,
            _deployment(upstream, "unavailable-hung-body", unbilled_statuses=(503,)),
            _deployment(upstream, "success", model=GEMINI, name="backup"),
            pricing={GROQ: OUTPUT_ONLY_PRICE, GEMINI: OUTPUT_ONLY_PRICE},
            timeout=3,
        )
        with TestClient(create_app()) as http:
            completed = http.post(CHAT_PATH, headers=bearer(key), json=CHAT_WITH_CAP)
            assert completed.status_code == 200
        assert upstream.wait_for_disconnect("unavailable-hung-body")
        assert [post.case for post in upstream.posts()] == ["unavailable-hung-body", "success"]
    first, second = _attempts(completed.headers["x-request-id"])
    assert first.state == "released" and _usage(first) == (None, None, None)
    assert second.state == "recorded" and _usage(second) == (5, 2, 7)


@pytest.mark.parametrize(
    "mock_case, usage, state, cost",
    [
        ("excess-usage", (5, 3, 8), "recorded", 3_000_000),
        ("mismatched-usage-total", (5, 2, 8), "unresolved", None),
    ],
)
def test_usage_that_exceeds_the_estimate_or_price_card_is_preserved(budget_env, capsys, mock_case, usage, state, cost):
    _, key = _client(capsys, TWO_OUTPUT_TOKENS_USD)
    with mock_upstream() as upstream:
        _configure(budget_env, _deployment(upstream, mock_case), pricing={GROQ: OUTPUT_ONLY_PRICE})
        with TestClient(create_app()) as http:
            completed = http.post(CHAT_PATH, headers=bearer(key), json=CHAT_WITH_CAP)
            assert completed.status_code == 200
            rejected = http.post(CHAT_PATH, headers=bearer(key), json=CHAT_WITH_CAP)
            _assert_rejection(rejected, "budget_exhausted")
        assert upstream.count(mock_case) == 1

    attempt, = _attempts(completed.headers["x-request-id"])
    assert attempt.state == state and attempt.reserved_picousd == 2_000_000 and attempt.cost_picousd == cost
    assert _usage(attempt) == usage


def test_missing_usage_holds_budget_until_admin_reconciles(budget_env, capsys):
    client_id, key = _client(capsys, TWO_OUTPUT_TOKENS_USD)
    reason = "Synthetic provider bill confirms zero charge."
    with mock_upstream() as upstream:
        _configure(budget_env, _deployment(upstream, "missing-usage"), pricing={GROQ: OUTPUT_ONLY_PRICE})
        with TestClient(create_app()) as http:
            first = http.post(CHAT_PATH, headers=bearer(key), json=CHAT_WITH_CAP)
            assert first.status_code == 200 and first.json()["usage"] is None
            held, = _attempts(first.headers["x-request-id"])
            assert held.state == "unresolved" and held.cost_picousd is None
            assert _usage(held) == (None, None, None)
            rejected = http.post(CHAT_PATH, headers=bearer(key), json=CHAT_WITH_CAP)
            _assert_rejection(rejected, "budget_exhausted")
            assert upstream.count("missing-usage") == 1
            report = admin_command(capsys, "usage", client_id, "--request-id", first.headers["x-request-id"])
            assert [row["attempt_id"] for row in report] == [held.attempt_id]
            admin_command(
                capsys, "reconcile-attempt", client_id, held.attempt_id,
                "--cost-usd", "0", "--reason", reason,
            )
            reconciled, = _attempts(first.headers["x-request-id"])
            assert reconciled.state == "reconciled" and reconciled.cost_picousd == 0
            assert _usage(reconciled) == (None, None, None)
            assert reconciled.reconciled_at is not None and reconciled.reconciliation_reason == reason
            assert http.post(CHAT_PATH, headers=bearer(key), json=CHAT_WITH_CAP).status_code == 200
            assert upstream.count("missing-usage") == 2


def test_unpriced_usage_is_recorded_for_unlimited_clients_only(budget_env, capsys):
    _, limited_key = _client(capsys, TWO_OUTPUT_TOKENS_USD)
    unlimited_id, unlimited_key = _client(capsys)
    with mock_upstream() as upstream:
        _configure(budget_env, _deployment(upstream, "success"), pricing={})
        with TestClient(create_app()) as http:
            rejected = http.post(CHAT_PATH, headers=bearer(limited_key), json=CHAT_WITH_CAP)
            _assert_rejection(rejected, "budget_unpriceable", status=503)
            assert upstream.posts() == ()
            allowed = http.post(CHAT_PATH, headers=bearer(unlimited_key), json=CHAT_WITH_CAP)
            assert allowed.status_code == 200
        row, = _attempts(allowed.headers["x-request-id"])
        assert row.client_id == unlimited_id and row.state == "unresolved"
        assert row.cost_picousd is None and row.reserved_picousd is None
        assert _usage(row) == (5, 2, 7)

        admin_command(capsys, "set-budget", unlimited_id, "--monthly-usd", "1.00")
        _configure(budget_env, _deployment(upstream, "success"), pricing={GROQ: OUTPUT_ONLY_PRICE})
        with TestClient(create_app()) as http:
            blocked = http.post(CHAT_PATH, headers=bearer(unlimited_key), json=CHAT_WITH_CAP)
            _assert_rejection(blocked, "budget_unpriceable", status=503)
        assert upstream.count("success") == 1


def test_failed_database_settlement_retains_existing_reservation(budget_env, capsys):
    _, key = _client(capsys, TWO_OUTPUT_TOKENS_USD)

    async def lock_usage_table_after_dispatch(url, upstream):
        engine = create_database_engine(Settings())
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=20) as http:
                completion = asyncio.create_task(
                    http.post(f"{url}/chat/completions", headers=bearer(key), json=CHAT_WITH_CAP)
                )
                try:
                    assert await asyncio.to_thread(upstream.wait_for_request, "timeout")
                    async with engine.begin() as lock:
                        await lock.execute(text("LOCK TABLE usage_attempts IN ACCESS EXCLUSIVE MODE"))
                        return await completion
                finally:
                    if not completion.done():
                        completion.cancel()
                        await asyncio.gather(completion, return_exceptions=True)
        finally:
            await engine.dispose()

    with mock_upstream() as upstream:
        _configure(budget_env, _deployment(upstream, "timeout"), pricing={GROQ: OUTPUT_ONLY_PRICE}, timeout=5)
        with serve_gateway(create_app()) as url:
            failed = asyncio.run(lock_usage_table_after_dispatch(url, upstream))
            _assert_rejection(failed, "accounting_unavailable", status=503)
            attempt, = _attempts(failed.headers["x-request-id"])
            assert attempt.state == "pending" and attempt.reserved_picousd == 2_000_000
            assert attempt.cost_picousd is None and _usage(attempt) == (None, None, None)
            blocked = httpx.post(f"{url}/chat/completions", headers=bearer(key), json=CHAT_WITH_CAP, trust_env=False)
            _assert_rejection(blocked, "budget_exhausted")
        assert upstream.count("timeout") == 1


def test_failed_completion_with_reported_usage_is_charged(budget_env, capsys):
    _, key = _client(capsys, TWO_OUTPUT_TOKENS_USD)
    with mock_upstream() as upstream:
        _configure(budget_env, _deployment(upstream, "malformed-shape"), pricing={GROQ: OUTPUT_ONLY_PRICE})
        with TestClient(create_app()) as http:
            failed = http.post(CHAT_PATH, headers=bearer(key), json=CHAT_WITH_CAP)
            assert failed.status_code == 502
            assert RAW_UPSTREAM_SECRET not in failed.text
            attempt, = _attempts(failed.headers["x-request-id"])
            assert attempt.state == "recorded" and attempt.outcome == "ambiguous"
            assert _usage(attempt) == (5, 2, 7) and attempt.cost_picousd == 2_000_000
            rejected = http.post(CHAT_PATH, headers=bearer(key), json=CHAT_WITH_CAP)
            _assert_rejection(rejected, "budget_exhausted")
        assert upstream.count("malformed-shape") == 1


def test_budget_admission_database_failure_prevents_dispatch(budget_env, capsys):
    _, key = _client(capsys, TWO_OUTPUT_TOKENS_USD)

    async def post_while_usage_table_is_locked(url):
        engine = create_database_engine(Settings())
        try:
            async with httpx.AsyncClient(trust_env=False, timeout=20) as http:
                async with engine.begin() as lock:
                    await lock.execute(text("LOCK TABLE usage_attempts IN ACCESS EXCLUSIVE MODE"))
                    return await http.post(f"{url}/chat/completions", headers=bearer(key), json=CHAT_WITH_CAP)
        finally:
            await engine.dispose()

    with mock_upstream() as upstream:
        _configure(budget_env, _deployment(upstream, "success"), pricing={GROQ: OUTPUT_ONLY_PRICE})
        with serve_gateway(create_app()) as url:
            rejected = asyncio.run(post_while_usage_table_is_locked(url))
            _assert_rejection(rejected, "accounting_unavailable", status=503)
            assert _attempts(rejected.headers["x-request-id"]) == []
            assert upstream.posts() == ()
            response = httpx.post(f"{url}/chat/completions", headers=bearer(key), json=CHAT_WITH_CAP, trust_env=False)
            assert response.status_code == 200
        assert upstream.count("success") == 1


def test_settlement_is_idempotent_and_fallback_keeps_the_admission_month(budget_env, capsys):
    client_id, _ = _client(capsys, "0.000004")
    january_request, february_request = uuid4().hex, uuid4().hex
    january, february = date(2026, 1, 1), date(2026, 2, 1)
    deployment = Deployment(name="primary", model=GROQ, base_url="http://127.0.0.1:9000/v1")
    price = Pricing(**OUTPUT_ONLY_PRICE)
    body = ChatRequest.model_validate(CHAT_WITH_CAP)
    reported = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}

    async def settle_after_rollover():
        engine = create_database_engine(Settings())
        sessions = create_session_factory(engine)
        try:
            budget_env.setattr(usage_accounting, "current_budget_period", lambda: january)
            accounting = usage_accounting.Accounting(sessions, client_id, january_request)
            first = await accounting.reserve(deployment, price, body, attempt_id=f"{january_request}-1")

            budget_env.setattr(usage_accounting, "current_budget_period", lambda: february)
            receipt = await accounting.settle(
                first, dispatched=True, usage=reported, outcome="explicit_rejection",
                error_code="upstream_unavailable", confirmed_unbilled=False,
            )
            assert receipt is not None and receipt.cost_picousd == 2_000_000
            duplicate = await accounting.settle(
                first, dispatched=False, usage=None, outcome="not_dispatched",
                error_code=None, confirmed_unbilled=True,
            )
            assert duplicate is None
            backup = await accounting.reserve(deployment, price, body, attempt_id=f"{january_request}-2")
            await accounting.settle(
                backup, dispatched=True, usage=reported, outcome="success", error_code=None, confirmed_unbilled=False,
            )

            later = usage_accounting.Accounting(sessions, client_id, february_request)
            new_attempt = await later.reserve(deployment, price, body, attempt_id=f"{february_request}-1")
            await later.settle(
                new_attempt, dispatched=True, usage=reported, outcome="success", error_code=None, confirmed_unbilled=False,
            )
        finally:
            await engine.dispose()

    asyncio.run(settle_after_rollover())
    first, backup = _attempts(january_request)
    later, = _attempts(february_request)
    assert first.period == backup.period == january and later.period == february
    assert first.outcome == "explicit_rejection" and first.state == "recorded"
    for month, cost in (("2026-01", 4_000_000), ("2026-02", 2_000_000)):
        report = admin_command(capsys, "usage", client_id, "--month", month)
        assert report["recorded_cost_picousd"] == cost
        assert report["reserved_picousd"] == 0

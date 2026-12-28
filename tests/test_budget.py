import asyncio
import json
from datetime import date, timedelta
from fastapi.testclient import TestClient
from uuid import uuid4

import pytest
from sqlalchemy import select

from llm_gateway.storage import accounting as usage_accounting
from llm_gateway.config import Deployment, Pricing, Settings
from llm_gateway.contracts import ChatRequest
from llm_gateway.storage.database import create_database_engine, create_session_factory
from llm_gateway.storage.models import UsageAttempt
from test_auth import admin_command, bearer
from mock_upstream import mock_upstream
from llm_gateway.main import create_app
from llm_gateway.providers.adapter import AttemptObservation, _read_usage

CHAT_PATH = "/v1/chat/completions"

GROQ = "groq/llama-3.1-8b-instant"
GEMINI = "gemini/gemini-2.5-flash"
CHAT = {"model": "gateway-default", "messages": [{"role": "user", "content": "synthetic request"}]}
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


def test_settlement_is_idempotent_and_fallback_keeps_the_admission_month(postgres_settings, monkeypatch, capsys):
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
            monkeypatch.setattr(usage_accounting, "current_budget_period", lambda: january)
            accounting = usage_accounting.Accounting(sessions, client_id, january_request)
            first = await accounting.reserve(deployment, price, body, attempt_id=f"{january_request}-1")

            monkeypatch.setattr(usage_accounting, "current_budget_period", lambda: february)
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

def test_payload_and_hosted_ceiling():
    body = ChatRequest.model_validate(CHAT_WITH_CAP)
    price = Pricing(input_microusd_per_million=1, output_microusd_per_million=3)
    local = Deployment(name="mock", model=GROQ, base_url="http://127.0.0.1/v1")
    hosted = Deployment(
        name="hosted", model=GROQ, base_url="https://api.groq.com/openai/v1",
        api_key_env="LLM_GATEWAY_PROVIDER_TEST", max_input_tokens=1000,
    )
    rich = ChatRequest.model_validate({
        **CHAT_WITH_CAP,
        "messages": [*CHAT["messages"], {"role": "tool", "tool_call_id": "abc", "content": "result"}],
        "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "reply", "schema": {"type": "object"}}},
    })
    estimate = usage_accounting._estimate_cost
    assert estimate(local, rich, price) > estimate(local, body, price)
    assert estimate(hosted, rich, price) == 1006


def test_provider_usage_requires_explainable_charges():
    usage = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    for provider, payload in (
        ("groq", {"usage": {**usage, "prompt_tokens_details": {"cached_tokens": 2}}}),
        ("openai", {"usage": usage, "service_tier": "priority"}),
        ("anthropic", {"usage": {"input_tokens": 3, "output_tokens": 2, "cache_read_input_tokens": 2}}),
        ("gemini", {"usageMetadata": {
            "promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7, "thoughtsTokenCount": 1,
        }}),
    ):
        observation = AttemptObservation()
        assert _read_usage(payload, provider, observation) == usage
        assert not observation.priceable
    observation = AttemptObservation()
    assert _read_usage({"usage": {**usage, "prompt_tokens": True}}, "groq", observation) is None
    assert observation.usage_present


def test_concurrent_reservations_and_reconciliation(postgres_settings, capsys):
    client_id, _ = _client(capsys, TWO_OUTPUT_TOKENS_USD)
    deployment = Deployment(name="primary", model=GROQ, base_url="http://127.0.0.1/v1")
    price = Pricing(**OUTPUT_ONLY_PRICE)
    body = ChatRequest.model_validate(CHAT_WITH_CAP)

    async def check():
        engine = create_database_engine(Settings())
        sessions = create_session_factory(engine)
        try:
            async def reserve():
                request_id = uuid4().hex
                account = usage_accounting.Accounting(sessions, client_id, request_id)
                return await account.reserve(deployment, price, body, attempt_id=f"{request_id}-1")

            results = await asyncio.gather(*(reserve() for _ in range(8)), return_exceptions=True)
            accepted = [item for item in results if isinstance(item, str)]
            assert len(accepted) == 1
            for item in results:
                if item != accepted[0]:
                    assert isinstance(item, usage_accounting.BudgetError) and item.code == "budget_exhausted"
            async with sessions.begin() as session:
                row = await session.get(UsageAttempt, accepted[0])
                row.created_at -= timedelta(minutes=6)
            return accepted[0]
        finally:
            await engine.dispose()

    attempt = asyncio.run(check())
    report = admin_command(capsys, "usage", client_id)
    assert report["pending_attempts"] == 1 and report["reserved_picousd"] == 2_000_000
    row = admin_command(capsys, "reconcile-attempt", client_id, attempt, "--cost-usd", "0.000003",
                        "--reason", "Verified invoice")
    assert row["state"] == "reconciled"
    report = admin_command(capsys, "usage", client_id)
    assert report["reserved_picousd"] == 0 and report["reconciled_cost_picousd"] == 3_000_000
def _assert_rejection(response, code, status=429):
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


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



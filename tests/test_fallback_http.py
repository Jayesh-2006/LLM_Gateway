import asyncio
import socket
from uuid import uuid4

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from llm_gateway.config import Settings
from llm_gateway.contracts import ChatRequest
from llm_gateway.main import create_app
from llm_gateway.providers.routing import complete_chat
from llm_gateway.storage import accounting
from llm_gateway.storage.database import create_database_engine, create_session_factory
from mock_upstream import MOCK_CONTENT, RAW_UPSTREAM_SECRET, mock_upstream
from test_auth import admin_command, bearer
from test_budget import CHAT, CHAT_PATH, GROQ, GEMINI, _attempts, _deployment, _configure, OUTPUT_ONLY_PRICE

def assert_attempts(posts, request_id, *cases):
    assert request_id
    assert [post.case for post in posts] == list(cases)
    assert [post.request_id for post in posts] == [request_id] * len(cases)
    assert [post.attempt_id for post in posts] == [
        f"{request_id}-{index}" for index in range(1, len(cases) + 1)
    ]



@pytest.fixture
def gateway(postgres_settings, redis_url, monkeypatch, capsys):
    def start(upstream, case, *, burst=10):
        client_id = admin_command(
            capsys, "create-client", uuid4().hex, "--rpm", 1, "--burst", burst,
        )["client_id"]
        key = admin_command(capsys, "issue-key", client_id)["api_key"]
        _configure(
            monkeypatch, _deployment(upstream, case, unbilled_statuses=[429, 503]),
            _deployment(upstream, "success", model=GEMINI, name="backup"),
            pricing={GROQ: OUTPUT_ONLY_PRICE, GEMINI: OUTPUT_ONLY_PRICE},
        )
        return TestClient(create_app(), headers=bearer(key))
    return start


@pytest.mark.parametrize("case", ["unavailable", "throttle"])
def test_fallback_is_one_client_request(gateway, case, monkeypatch):
    monkeypatch.setenv("LLM_GATEWAY_TOTAL_TIMEOUT_SECONDS", "90")
    monkeypatch.setenv("LLM_GATEWAY_UPSTREAM_TIMEOUT_SECONDS", "60")
    with mock_upstream() as upstream, gateway(upstream, case, burst=2) as client:
        for _ in range(2):
            response = client.post(CHAT_PATH, json=CHAT)
            assert response.status_code == 200
            assert response.json()["model"] == CHAT["model"]
            assert response.json()["choices"][0]["message"]["content"] == MOCK_CONTENT
            request_id = response.headers["x-request-id"]
            assert_attempts(upstream.posts()[-2:], request_id, case, "success")
            assert [row.state for row in _attempts(request_id)] == ["released", "recorded"]
        rejected = client.post(CHAT_PATH, json=CHAT)
        assert rejected.status_code == 429
        assert rejected.json()["error"]["code"] == "client_rate_limited"
        assert 0 < int(rejected.headers["retry-after"]) <= 60
        assert len(upstream.posts()) == 4
        scrape = client.get("/metrics")
        assert scrape.status_code == 200
        assert 'handler="/v1/chat/completions"' in scrape.text
        assert 'llm_gateway_upstream_attempts_total{outcome="success",provider="gemini"} 2.0' in scrape.text
        assert "llm_gateway_rate_limit_rejections_total 1.0" in scrape.text
        assert 'llm_gateway_tokens_total{direction="output"} 4.0' in scrape.text
        assert "llm_gateway_recorded_cost_usd_total 4e-06" in scrape.text
        assert "llm_gateway_unresolved_holds " in scrape.text
        assert "llm_gateway_fallbacks_total" in scrape.text
        assert client.headers["authorization"].split()[-1] not in scrape.text
        assert CHAT["messages"][0]["content"] not in scrape.text


@pytest.mark.parametrize("case, status, code", [
    ("bad-request", 502, "upstream_error"),
    ("server-error", 502, "upstream_error"),
    ("dropped", 502, "upstream_connection_error"),
    ("malformed-shape", 502, "upstream_invalid_response"),
    ("malformed-json", 502, "upstream_invalid_response"),
    ("redirect", 502, "upstream_invalid_response"),
    ("timeout", 504, "upstream_timeout"),
])
def test_no_fallback(gateway, monkeypatch, case, status, code):
    monkeypatch.setenv("LLM_GATEWAY_TOTAL_TIMEOUT_SECONDS", "1")
    with mock_upstream() as upstream, gateway(upstream, case) as client:
        response = client.post(CHAT_PATH, json=CHAT)
        assert response.status_code == status
        assert response.json()["error"]["code"] == code
        assert RAW_UPSTREAM_SECRET not in response.text
        assert_attempts(upstream.posts(), response.headers["x-request-id"], case)
        attempt, = _attempts(response.headers["x-request-id"])
        assert attempt.dispatched
        assert attempt.state == ("recorded" if case == "malformed-shape" else "unresolved")


def test_request_boundary(gateway):
    with mock_upstream() as upstream, gateway(upstream, "success") as client:
        response = client.post(CHAT_PATH, json=CHAT, headers={"Authorization": "Basic invalid"})
        assert response.status_code == 401 and response.headers["www-authenticate"] == "Bearer"
        assert response.json()["error"]["code"] == "invalid_api_key"
        for payload, status in [({**CHAT, "stream": True}, 400), ({**CHAT, "model": "unknown"}, 404)]:
            response = client.post(CHAT_PATH, json=payload)
            assert response.status_code == status and response.headers["x-request-id"]
        for content in (b"x" * (1024**2 + 1), iter([b"x" * 1024**2, b"y"])):
            response = client.post(CHAT_PATH, content=content)
            assert response.status_code == 413
        assert upstream.posts() == ()


def test_redis_failure_is_sanitized(gateway, monkeypatch):
    with socket.socket() as unavailable, mock_upstream() as upstream:
        unavailable.bind(("127.0.0.1", 0))
        port = unavailable.getsockname()[1]
        monkeypatch.setenv("LLM_GATEWAY_REDIS_URL", f"redis://:fixture-password@127.0.0.1:{port}/0")
        with gateway(upstream, "success") as client:
            response = client.post(CHAT_PATH, json=CHAT)
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "rate_limiter_unavailable"
        assert "fixture-password" not in response.text
        assert upstream.posts() == ()


@pytest.mark.parametrize("failure", ["cancel", "settlement"])
def test_interruption_preserves_hold_and_stops_fallback(postgres_settings, capsys, monkeypatch, failure):
    client_id = admin_command(capsys, "create-client", uuid4().hex)["client_id"]
    request_id = uuid4().hex
    monkeypatch.setattr(accounting, "_DATABASE_TIMEOUT_SECONDS", 1)

    async def check():
        settings = Settings(
            deployments=[
                {"name": "primary", "model": GROQ, "base_url": "http://127.0.0.1/v1"},
                {"name": "backup", "model": GEMINI, "base_url": "http://127.0.0.1/v1"},
            ],
            pricing={GROQ: OUTPUT_ONLY_PRICE, GEMINI: OUTPUT_ONLY_PRICE},
        )
        engine = create_database_engine(settings)
        account = accounting.Accounting(create_session_factory(engine), client_id, request_id)
        started = asyncio.Event()
        release = asyncio.Event()
        posts = []

        async def mock(request):
            posts.append(request)
            assert engine.pool.checkedout() == 0
            started.set()
            await release.wait()
            return httpx.Response(503)

        async def connected():
            return False

        task = asyncio.create_task(complete_chat(
            settings=settings, body=ChatRequest.model_validate(CHAT), accounting=account,
            transport=httpx.MockTransport(mock), disconnected=connected,
        ))
        try:
            await asyncio.wait_for(started.wait(), 10)
            if failure == "cancel":
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                async with engine.begin() as lock:
                    await lock.execute(text("LOCK TABLE usage_attempts IN ACCESS EXCLUSIVE MODE"))
                    release.set()
                    with pytest.raises(accounting.BudgetError, match="unavailable"):
                        await task
            assert len(posts) == 1
        finally:
            if not task.done():
                task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await engine.dispose()

    asyncio.run(check())
    attempt, = _attempts(request_id)
    assert attempt.state == ("unresolved" if failure == "cancel" else "pending")
    assert attempt.reserved_picousd > 0 and attempt.cost_picousd is None

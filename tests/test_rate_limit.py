import asyncio
import json
import os
import socket
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from openai import OpenAI, RateLimitError
from redis.asyncio import Redis

from llm_gateway.main import create_app
from llm_gateway.security.rate_limit import TokenBucket
from mock_upstream import mock_upstream
from test_auth import CHAT_PATH, admin_command, bearer
from test_chat_http import CHAT, serve_gateway
from test_fallback_http import GEMINI, GROQ, assert_attempts


@pytest.fixture
def redis_url(monkeypatch):
    url = os.environ.get("LLM_GATEWAY_TEST_REDIS_URL")
    if not url:
        pytest.skip("Set LLM_GATEWAY_TEST_REDIS_URL to a disposable Redis instance")
    monkeypatch.setenv("LLM_GATEWAY_REDIS_URL", url)
    return url


def _bucket_key(client_id):
    return f"llm-gateway:rate-limit:{client_id}"


def test_real_redis_bucket_refills_up_to_burst_and_sets_expiry(redis_url):
    async def check():
        client_id = uuid4().int
        key = _bucket_key(client_id)
        expiring_client = uuid4().int
        expiring_key = _bucket_key(expiring_client)
        async with Redis.from_url(redis_url) as redis:
            bucket = TokenBucket(redis)
            try:
                assert await bucket.acquire(client_id, 1, 2) is None
                assert await bucket.acquire(client_id, 1, 2) is None
                assert 0 < await bucket.acquire(client_id, 1, 2) <= 60

                # Backdate an empty bucket using Redis time to exercise refill without sleeping.
                seconds, micros = await redis.time()
                now_ms = seconds * 1000 + micros // 1000
                await redis.hset(key, mapping={"credit": 0, "updated_ms": now_ms - 30_000})
                assert 20 <= await bucket.acquire(client_id, 1, 2) <= 30

                # A future timestamp models a backward step in Redis's clock.
                await redis.hset(key, mapping={"credit": 0, "updated_ms": now_ms + 30_000})
                assert 80 <= await bucket.acquire(client_id, 1, 2) <= 90

                await redis.hset(key, mapping={"credit": 0, "updated_ms": now_ms - 180_000})
                assert await bucket.acquire(client_id, 1, 2) is None
                assert await bucket.acquire(client_id, 1, 2) is None
                assert 0 < await bucket.acquire(client_id, 1, 2) <= 60
                assert 0 < await redis.pttl(key) <= 120_000

                assert await bucket.acquire(expiring_client, 600, 1) is None
                await asyncio.sleep(0.2)
                assert await redis.exists(expiring_key) == 0
                assert await bucket.acquire(expiring_client, 600, 1) is None
            finally:
                await redis.delete(key, expiring_key)

    asyncio.run(check())


def test_real_redis_bucket_admits_only_the_burst_under_concurrency(redis_url):
    async def check():
        client_id = uuid4().int
        async with Redis.from_url(redis_url) as redis:
            bucket = TokenBucket(redis)
            try:
                results = await asyncio.gather(*(bucket.acquire(client_id, 1, 5) for _ in range(32)))
                assert results.count(None) == 5
                assert all(0 < retry <= 60 for retry in results if retry is not None)
            finally:
                await redis.delete(_bucket_key(client_id))

    asyncio.run(check())


def test_real_redis_limits_clients_across_keys_and_counts_fallback_once(
    postgres_settings, redis_url, monkeypatch, capsys
):
    first_id = admin_command(
        capsys, "create-client", f"Shared limit {uuid4().hex}", "--rpm", 1, "--burst", 1
    )["client_id"]
    other_id = admin_command(
        capsys, "create-client", f"Isolated limit {uuid4().hex}"
    )["client_id"]
    updated = admin_command(capsys, "set-rate-limit", other_id, "--rpm", 1, "--burst", 1)
    assert (updated["rpm"], updated["burst"]) == (1, 1)
    first_key = admin_command(capsys, "issue-key", first_id)["api_key"]
    shared_key = admin_command(capsys, "issue-key", first_id)["api_key"]
    other_key = admin_command(capsys, "issue-key", other_id)["api_key"]

    async def clean_redis():
        async with Redis.from_url(redis_url) as redis:
            await redis.delete(_bucket_key(first_id), _bucket_key(other_id))

    try:
        with mock_upstream() as upstream:
            monkeypatch.setenv("LLM_GATEWAY_MODEL_ALIAS", CHAT["model"])
            monkeypatch.setenv("LLM_GATEWAY_MAX_ATTEMPTS", "2")
            monkeypatch.setenv(
                "LLM_GATEWAY_DEPLOYMENTS",
                json.dumps([
                    {"name": "primary", "model": GROQ, "base_url": upstream.base_url("unavailable")},
                    {"name": "backup", "model": GEMINI, "base_url": upstream.base_url("success")},
                ]),
            )
            with serve_gateway(create_app()) as base_url, OpenAI(
                base_url=base_url, api_key=first_key, max_retries=0, timeout=20
            ) as sdk:
                first = sdk.chat.completions.create(**CHAT)
                assert first.usage.total_tokens == 7
                assert_attempts(upstream.posts(), first._request_id, "unavailable", "success")

                with pytest.raises(RateLimitError) as rejected:
                    sdk.with_options(api_key=shared_key).chat.completions.create(**CHAT)
                response = rejected.value.response
                assert response.status_code == 429
                assert response.json()["error"]["code"] == "client_rate_limited"
                assert 0 < int(response.headers["retry-after"]) <= 60
                assert response.headers["x-request-id"]
                assert len(upstream.posts()) == 2

                other = sdk.with_options(api_key=other_key).chat.completions.create(**CHAT)
                assert other.usage.total_tokens == 7
                assert_attempts(upstream.posts()[2:], other._request_id, "unavailable", "success")
                with pytest.raises(RateLimitError):
                    sdk.with_options(api_key=other_key).chat.completions.create(**CHAT)
                assert len(upstream.posts()) == 4
    finally:
        asyncio.run(clean_redis())


def test_redis_connection_failure_fails_closed(postgres_settings, monkeypatch, capsys, caplog):
    client_id = admin_command(capsys, "create-client", f"Redis failure {uuid4().hex}")["client_id"]
    key = admin_command(capsys, "issue-key", client_id)["api_key"]

    with socket.socket() as unavailable, mock_upstream() as upstream:
        unavailable.bind(("127.0.0.1", 0))
        port = unavailable.getsockname()[1]
        monkeypatch.setenv("LLM_GATEWAY_REDIS_URL", f"redis://:fixture-password@127.0.0.1:{port}/0")
        monkeypatch.setenv("LLM_GATEWAY_UPSTREAM_BASE_URL", upstream.base_url("success"))
        monkeypatch.setenv("LLM_GATEWAY_MODEL_ALIAS", CHAT["model"])
        with TestClient(create_app()) as client:
            response = client.post(CHAT_PATH, json=CHAT, headers=bearer(key))
            assert client.get("/health").status_code == 200
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "rate_limiter_unavailable"
        assert response.headers["x-request-id"]
        assert "fixture-password" not in response.text + caplog.text
        assert key not in response.text + caplog.text
        assert upstream.count() == 0

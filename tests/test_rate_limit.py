import asyncio
import os
import socket
from uuid import uuid4

import pytest
from fastapi import HTTPException
from redis.asyncio import Redis

from llm_gateway.config import Settings
from llm_gateway.security.auth import AuthenticatedClient
from llm_gateway.security.rate_limit import TokenBucket, create_redis, enforce_rate_limit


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


def test_client_isolation_and_retry_after(monkeypatch):
    keys = set()

    async def evaluate(script, count, key, rpm, burst):
        assert count == 1
        if key in keys:
            return 60
        keys.add(key)
        return 0

    async def check():
        async with Redis() as redis:
            monkeypatch.setattr(redis, "eval", evaluate)
            bucket = TokenBucket(redis)
            client = AuthenticatedClient(1, 1, 1)
            await enforce_rate_limit(bucket, client)
            with pytest.raises(HTTPException) as rejected:
                await enforce_rate_limit(bucket, client)
            assert rejected.value.status_code == 429
            assert rejected.value.headers == {"Retry-After": "60"}
            await enforce_rate_limit(bucket, AuthenticatedClient(2, 1, 1))
            assert keys == {_bucket_key(1), _bucket_key(2)}

    asyncio.run(check())


def test_redis_connection_failure_fails_closed():
    async def check():
        with socket.socket() as unavailable:
            unavailable.bind(("127.0.0.1", 0))
            port = unavailable.getsockname()[1]
            settings = Settings(redis_url=f"redis://:fixture-password@127.0.0.1:{port}/0")
            async with create_redis(settings) as redis:
                with pytest.raises(HTTPException) as error:
                    await enforce_rate_limit(TokenBucket(redis), AuthenticatedClient(1, 1, 1))
                assert error.value.status_code == 503
                assert "fixture-password" not in str(error.value)

    asyncio.run(check())

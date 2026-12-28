import asyncio

from fastapi import HTTPException
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import RedisError

from ..config import Settings
from .auth import AuthenticatedClient
from redis.asyncio import Redis


# One request costs 60,000 units, so RPM units refill each millisecond.
_ACQUIRE = """
local key = KEYS[1]
local rpm = tonumber(ARGV[1])
local units_per_request = 60000
local capacity = tonumber(ARGV[2]) * units_per_request
local full_refill_ms = math.ceil(capacity / rpm)

local time = redis.call('TIME')
local now_ms = tonumber(time[1]) * 1000 + math.floor(tonumber(time[2]) / 1000)
local state = redis.call('HMGET', key, 'credit', 'updated_ms')
local credit = capacity
local updated_ms = now_ms
if state[1] or state[2] then
    credit = tonumber(state[1])
    updated_ms = tonumber(state[2])
    if not credit or not updated_ms then
        return redis.error_reply('ERR invalid token bucket state')
    end
end

-- A backward clock step cannot earn refill credit or move the timestamp back.
local effective_ms = math.max(now_ms, updated_ms)
local clock_wait_ms = effective_ms - now_ms
local elapsed_ms = math.min(effective_ms - updated_ms, full_refill_ms)
credit = math.min(capacity, credit + elapsed_ms * rpm)

local retry_after = 0
if credit >= units_per_request then
    credit = credit - units_per_request
else
    local refill_ms = math.ceil((units_per_request - credit) / rpm)
    retry_after = math.ceil((clock_wait_ms + refill_ms) / 1000)
end

redis.call('HSET', key, 'credit', credit, 'updated_ms', effective_ms)
redis.call('PEXPIRE', key, clock_wait_ms + full_refill_ms)
return retry_after
"""


class TokenBucket:
    def __init__(self, redis: Redis) -> None:
        self.redis = redis

    async def acquire(self, client_id: int, rpm: int, burst: int) -> int | None:
        key = f"llm-gateway:rate-limit:{client_id}"
        retry_after = await self.redis.eval(_ACQUIRE, 1, key, rpm, burst)
        return retry_after or None


_REDIS_TIMEOUT_SECONDS = 2.0


def create_redis(settings: Settings) -> Redis:
    return Redis.from_url(
        settings.redis_url.get_secret_value(),
        socket_connect_timeout=_REDIS_TIMEOUT_SECONDS,
        socket_timeout=_REDIS_TIMEOUT_SECONDS,
        retry=Retry(NoBackoff(), 0),
    )


async def enforce_rate_limit(bucket: TokenBucket, client: AuthenticatedClient) -> None:
    try:
        async with asyncio.timeout(_REDIS_TIMEOUT_SECONDS):
            retry_after = await bucket.acquire(client.id, client.rpm, client.burst)
    except (RedisError, TimeoutError):
        raise HTTPException(503, "Rate limiting is unavailable.") from None
    if retry_after is not None:
        raise HTTPException(
            429, "The client request rate limit was reached.",
            headers={"Retry-After": str(retry_after)},
        )

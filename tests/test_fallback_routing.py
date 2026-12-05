import asyncio
from time import monotonic

import httpx
import pytest

from llm_gateway.providers.adapter import UpstreamError
from llm_gateway.config import Settings
from llm_gateway.contracts import ChatRequest
from llm_gateway.providers.routing import AttemptRecord, complete_chat
from mock_upstream import mock_upstream
from test_chat_http import CHAT
from test_fallback_http import GEMINI, GROQ, assert_attempts


USAGE = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
REQUEST_ID = "routing-test"


async def route(settings, attempts):
    async with httpx.AsyncHTTPTransport(retries=0, trust_env=False) as transport:
        return await complete_chat(
            settings=settings,
            body=ChatRequest.model_validate(CHAT),
            request_id=REQUEST_ID,
            disconnected=asyncio.Event(),
            attempts=attempts,
            transport=transport,
        )


@pytest.mark.parametrize(
    "backup_case, backup_usage",
    [("success", USAGE), ("missing-usage", None)],
)
def test_attempt_records_distinguish_rejection_and_success(backup_case, backup_usage):
    with mock_upstream() as upstream:
        settings = Settings(
            _env_file=None,
            deployments=(
                {"name": "primary", "model": GEMINI, "base_url": upstream.base_url("throttle")},
                {"name": "backup", "model": GROQ, "base_url": upstream.base_url(backup_case)},
            ),
        )
        attempts = []
        completion = asyncio.run(route(settings, attempts))
        assert completion.model_dump()["usage"] == backup_usage
        assert attempts == [
            AttemptRecord(
                REQUEST_ID, f"{REQUEST_ID}-1", "primary", "explicit_rejection",
                None, "upstream_rate_limited", True,
            ),
            AttemptRecord(
                REQUEST_ID, f"{REQUEST_ID}-2", "backup", "success", backup_usage, None, True,
            ),
        ]
        assert_attempts(upstream.posts(), REQUEST_ID, "throttle", backup_case)


def test_failed_completion_keeps_usage_reported_by_upstream():
    with mock_upstream() as upstream:
        settings = Settings(
            _env_file=None, upstream_base_url=upstream.base_url("malformed-shape")
        )
        attempts = []
        with pytest.raises(UpstreamError) as caught:
            asyncio.run(route(settings, attempts))
        assert caught.value.status_code == 502
        assert attempts == [
            AttemptRecord(
                REQUEST_ID, f"{REQUEST_ID}-1", "primary", "ambiguous",
                USAGE, "upstream_invalid_response", True,
            ),
        ]
        assert_attempts(upstream.posts(), REQUEST_ID, "malformed-shape")


def test_total_timeout_bounds_a_held_fallback_attempt():
    with mock_upstream() as upstream:
        settings = Settings(
            _env_file=None,
            upstream_timeout_seconds=10,
            total_timeout_seconds=3,
            deployments=(
                {"name": "primary", "model": GEMINI, "base_url": upstream.base_url("unavailable")},
                {"name": "backup", "model": GROQ, "base_url": upstream.base_url("timeout")},
            ),
        )
        attempts = []
        started = monotonic()
        with pytest.raises(UpstreamError) as caught:
            asyncio.run(route(settings, attempts))
        assert monotonic() - started < 7
        assert caught.value.status_code == 504
        assert upstream.wait_for_disconnect("timeout")
        assert attempts == [
            AttemptRecord(
                REQUEST_ID, f"{REQUEST_ID}-1", "primary", "explicit_rejection",
                None, "upstream_unavailable", True,
            ),
            AttemptRecord(
                REQUEST_ID, f"{REQUEST_ID}-2", "backup", "ambiguous",
                None, "upstream_timeout", True,
            ),
        ]
        assert_attempts(upstream.posts(), REQUEST_ID, "unavailable", "timeout")

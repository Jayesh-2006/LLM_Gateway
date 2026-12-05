import asyncio
from functools import partial

import httpx
import pytest

from llm_gateway.providers.adapter import UpstreamError, complete
from mock_upstream import MOCK_CONTENT, RAW_UPSTREAM_SECRET, mock_upstream


groq_completion = partial(
    complete,
    upstream_model="groq/llama-3.1-8b-instant",
    timeout=10,
    messages=[{"role": "user", "content": "synthetic test message"}],
    max_tokens=64,
    temperature=None,
)
gemini_completion = partial(groq_completion, upstream_model="gemini/gemini-2.5-flash")


def test_redirect_target_is_never_dispatched_to():
    with mock_upstream() as upstream:
        with pytest.raises(UpstreamError) as caught:
            asyncio.run(groq_completion(base_url=upstream.base_url("redirect")))

        assert caught.value.status_code == 502
        assert RAW_UPSTREAM_SECRET not in str(caught.value)
        assert upstream.count("redirect") == 1
        assert upstream.count("redirect-target") == 0


@pytest.mark.parametrize("max_tokens", [None, 64])
def test_gemini_continuation_never_becomes_success(max_tokens):
    with mock_upstream() as upstream:
        with pytest.raises(UpstreamError) as caught:
            asyncio.run(
                gemini_completion(
                    base_url=upstream.base_url("continuation"),
                    max_tokens=max_tokens,
                )
            )

        assert caught.value.status_code == 502
        assert caught.value.code == "upstream_invalid_response"
        assert upstream.count("continuation") == 1


def test_native_gemini_success_is_normalized():
    with mock_upstream() as upstream:
        completion = asyncio.run(gemini_completion(base_url=upstream.base_url()))

        assert completion["choices"][0]["message"]["content"] == MOCK_CONTENT
        assert completion["usage"] == {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        assert upstream.count() == 1


def test_dropped_response_is_not_replayed():
    with mock_upstream() as upstream:
        with pytest.raises(UpstreamError) as caught:
            asyncio.run(groq_completion(base_url=upstream.base_url("dropped")))

        assert caught.value.status_code == 502
        assert caught.value.code == "upstream_connection_error"
        assert upstream.count("dropped") == 1


def test_attempt_blocks_a_second_sdk_dispatch_with_shared_pool(monkeypatch):
    async def dispatch_twice(*, client, api_base, **_kwargs):
        url = f"{api_base}/chat/completions"
        assert (await client.post(url, json={})).status_code == 200
        await client.post(url, json={})

    async def exercise(upstream):
        async with httpx.AsyncHTTPTransport(retries=0, trust_env=False) as transport:
            with pytest.raises(UpstreamError) as caught:
                await groq_completion(base_url=upstream.base_url(), transport=transport)
            assert caught.value.code == "upstream_invalid_response"

    monkeypatch.setattr("llm_gateway.providers.adapter.litellm.acompletion", dispatch_twice)
    with mock_upstream() as upstream:
        asyncio.run(exercise(upstream))
        assert upstream.count() == 1


def test_cancellation_propagates_and_closes_upstream_socket():
    async def cancel_request(upstream):
        attempt = asyncio.create_task(groq_completion(base_url=upstream.base_url("timeout")))
        try:
            assert await asyncio.to_thread(upstream.wait_for_request, "timeout", 8)
        finally:
            attempt.cancel()
            with pytest.raises(asyncio.CancelledError):
                await attempt
        assert await asyncio.to_thread(upstream.wait_for_disconnect, "timeout")

    with mock_upstream() as upstream:
        asyncio.run(cancel_request(upstream))
        assert upstream.count("timeout") == 1


def test_success_closes_idle_upstream_connection():
    with mock_upstream() as upstream:
        completion = asyncio.run(groq_completion(base_url=upstream.base_url("keepalive")))

        assert completion["choices"][0]["message"]["content"] == MOCK_CONTENT
        assert upstream.wait_for_disconnect("keepalive")
        assert upstream.count("keepalive") == 1


@pytest.mark.parametrize(
    "failure, expected_code",
    [("dropped", "upstream_connection_error"), ("timeout", "upstream_timeout"), ("cancelled", None)],
)
def test_shared_pool_recovers_after_failed_connection(failure, expected_code):
    async def exercise(upstream):
        limits = httpx.Limits(max_connections=1)
        async with httpx.AsyncHTTPTransport(limits=limits, retries=0, trust_env=False) as transport:
            await groq_completion(base_url=upstream.base_url(), transport=transport)
            if failure == "cancelled":
                task = asyncio.create_task(
                    groq_completion(base_url=upstream.base_url("timeout"), transport=transport)
                )
                try:
                    assert await asyncio.to_thread(upstream.wait_for_request, "timeout")
                finally:
                    task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await task
            else:
                with pytest.raises(UpstreamError) as caught:
                    await groq_completion(
                        base_url=upstream.base_url(failure),
                        timeout=1 if failure == "timeout" else 10,
                        transport=transport,
                    )
                assert caught.value.code == expected_code
            if failure != "dropped":
                assert await asyncio.to_thread(upstream.wait_for_disconnect, "timeout")

            completion = await groq_completion(base_url=upstream.base_url(), transport=transport)
            assert completion["choices"][0]["message"]["content"] == MOCK_CONTENT

    with mock_upstream() as upstream:
        asyncio.run(exercise(upstream))
        initial, failed, resumed = upstream.posts()
        assert [initial.case, failed.case, resumed.case] == [
            "success", "dropped" if failure == "dropped" else "timeout", "success",
        ]
        assert initial.connection_id == failed.connection_id
        assert resumed.connection_id != failed.connection_id

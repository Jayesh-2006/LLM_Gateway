import asyncio
import json
from contextlib import contextmanager

import httpx
import pytest
from openai import OpenAI

from mock_upstream import MOCK_CONTENT, RAW_UPSTREAM_SECRET, mock_upstream
from test_chat_http import CHAT, regression_app, serve_gateway


GROQ = "groq/llama-3.1-8b-instant"
GEMINI = "gemini/gemini-2.5-flash"


@pytest.fixture
def pooled_gateway(monkeypatch, allow_rate_limit):
    @contextmanager
    def start(*deployments, max_attempts=None, timeout=10):
        with mock_upstream() as upstream, monkeypatch.context() as env:
            env.setenv("LLM_GATEWAY_MODEL_ALIAS", CHAT["model"])
            env.setenv("LLM_GATEWAY_UPSTREAM_TIMEOUT_SECONDS", str(timeout))
            env.setenv("LLM_GATEWAY_TOTAL_TIMEOUT_SECONDS", "20")
            if max_attempts is None:
                env.delenv("LLM_GATEWAY_MAX_ATTEMPTS", raising=False)
            else:
                env.setenv("LLM_GATEWAY_MAX_ATTEMPTS", str(max_attempts))
            env.setenv(
                "LLM_GATEWAY_DEPLOYMENTS",
                json.dumps(
                    [
                        {
                            "name": f"mock-{index}",
                            "model": model,
                            "base_url": upstream.base_url(case),
                        }
                        for index, (model, case) in enumerate(deployments, start=1)
                    ]
                ),
            )
            with serve_gateway(regression_app(env)) as base_url:
                yield base_url, upstream

    return start


def post_chat(base_url, payload=CHAT):
    return httpx.post(
        f"{base_url}/chat/completions", json=payload, trust_env=False, timeout=20
    )


def assert_attempts(posts, request_id, *cases):
    assert request_id
    assert [post.case for post in posts] == list(cases)
    assert [post.request_id for post in posts] == [request_id] * len(cases)
    assert [post.attempt_id for post in posts] == [
        f"{request_id}-{index}" for index in range(1, len(cases) + 1)
    ]


def test_primary_success_uses_one_attempt(pooled_gateway):
    with pooled_gateway((GROQ, "success"), (GEMINI, "truncated")) as (base_url, upstream):
        response = post_chat(base_url)
        assert response.status_code == 200
        assert response.json()["choices"][0]["finish_reason"] == "stop"
        assert_attempts(upstream.posts(), response.headers["x-request-id"], "success")


def test_groq_503_falls_back_to_gemini(pooled_gateway):
    with pooled_gateway((GROQ, "unavailable"), (GEMINI, "success")) as (base_url, upstream):
        response = post_chat(base_url)
        assert response.status_code == 200
        result = response.json()
        assert result["model"] == CHAT["model"]
        assert result["choices"][0]["message"]["content"] == MOCK_CONTENT
        assert result["usage"] == {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        posts = upstream.posts()
        assert_attempts(posts, response.headers["x-request-id"], "unavailable", "success")
        assert posts[0].path.endswith("/chat/completions")
        assert posts[1].path.endswith(":generateContent")
        assert posts[0].connection_id == posts[1].connection_id


def test_gemini_429_falls_back_with_explicit_missing_usage_for_sdk(pooled_gateway):
    with pooled_gateway((GEMINI, "throttle"), (GROQ, "missing-usage")) as (
        base_url, upstream
    ), OpenAI(base_url=base_url, api_key="local-test", max_retries=0, timeout=20) as client:
        completion = client.chat.completions.create(**CHAT)
        assert completion.model == CHAT["model"]
        assert completion.usage is None
        assert "usage" in completion.model_fields_set
        posts = upstream.posts()
        assert_attempts(posts, completion._request_id, "throttle", "missing-usage")
        assert posts[0].path.endswith(":generateContent")
        assert posts[1].path.endswith("/chat/completions")


def test_exhausted_pool_returns_sanitized_last_error(pooled_gateway, caplog, capsys):
    with pooled_gateway((GROQ, "unavailable"), (GEMINI, "throttle")) as (base_url, upstream):
        response = post_chat(base_url)
        assert response.status_code == 429
        assert response.json()["error"] == {
            "type": "rate_limit_error",
            "message": "The upstream rate limit was reached.",
            "param": None,
            "code": "upstream_rate_limited",
        }
        assert "retry-after" not in response.headers
        assert_attempts(upstream.posts(), response.headers["x-request-id"], "unavailable", "throttle")
    captured = capsys.readouterr()
    for value in (RAW_UPSTREAM_SECRET, CHAT["messages"][0]["content"]):
        assert value not in response.text + caplog.text + captured.out + captured.err


@pytest.mark.parametrize(
    "payload, status",
    [({**CHAT, "stream": True}, 400), ({**CHAT, "model": "unknown"}, 404)],
)
def test_invalid_client_requests_never_dispatch(pooled_gateway, payload, status):
    with pooled_gateway((GROQ, "unavailable"), (GEMINI, "success")) as (base_url, upstream):
        response = post_chat(base_url, payload)
        assert response.status_code == status
        assert response.headers["x-request-id"]
        assert upstream.posts() == ()


@pytest.mark.parametrize(
    "case, status, code",
    [
        ("bad-request", 502, "upstream_error"),
        ("server-error", 502, "upstream_error"),
        ("dropped", 502, "upstream_connection_error"),
        ("malformed-shape", 502, "upstream_invalid_response"),
        ("timeout", 504, "upstream_timeout"),
    ],
)
def test_terminal_or_ambiguous_failures_do_not_fallback(pooled_gateway, case, status, code):
    timeout = 2 if case == "timeout" else 10
    with pooled_gateway((GROQ, case), (GEMINI, "success"), timeout=timeout) as (base_url, upstream):
        response = post_chat(base_url)
        assert response.status_code == status
        assert response.json()["error"]["code"] == code
        assert RAW_UPSTREAM_SECRET not in response.text
        assert_attempts(upstream.posts(), response.headers["x-request-id"], case)


def test_disconnect_cancels_active_attempt_without_fallback(pooled_gateway):
    async def disconnect(base_url, upstream):
        async with httpx.AsyncClient(trust_env=False, timeout=20) as client:
            task = asyncio.create_task(client.post(f"{base_url}/chat/completions", json=CHAT))
            try:
                assert await asyncio.to_thread(upstream.wait_for_request, "timeout")
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task

    with pooled_gateway((GROQ, "timeout"), (GEMINI, "success"), timeout=20) as (
        base_url, upstream
    ):
        asyncio.run(disconnect(base_url, upstream))
        assert upstream.wait_for_disconnect("timeout")
    post, = upstream.posts()
    assert_attempts((post,), post.request_id, "timeout")


@pytest.mark.parametrize(
    "max_attempts, expected_status, expected_cases",
    [(None, 429, ("unavailable", "throttle")), (1, 503, ("unavailable",))],
)
def test_attempt_limit_caps_a_three_deployment_pool(
    pooled_gateway, max_attempts, expected_status, expected_cases
):
    with pooled_gateway(
        (GROQ, "unavailable"), (GEMINI, "throttle"), (GROQ, "success"), max_attempts=max_attempts
    ) as (base_url, upstream):
        response = post_chat(base_url)
        assert response.status_code == expected_status
        assert_attempts(upstream.posts(), response.headers["x-request-id"], *expected_cases)


def test_concurrent_requests_have_independent_fallback_and_attempt_ids(pooled_gateway):
    async def send_requests(base_url):
        async with httpx.AsyncClient(trust_env=False, timeout=20) as client:
            concurrent = await asyncio.gather(
                *(client.post(f"{base_url}/chat/completions", json=CHAT) for _ in range(8))
            )
            followup = await client.post(f"{base_url}/chat/completions", json=CHAT)
            return concurrent, followup

    with pooled_gateway((GROQ, "unavailable"), (GEMINI, "success")) as (base_url, upstream):
        responses, followup = asyncio.run(send_requests(base_url))
        assert all(response.status_code == 200 for response in responses)
        assert followup.status_code == 200
        request_ids = {response.headers["x-request-id"] for response in responses}
        assert len(request_ids) == 8
        *posts, followup_primary, followup_backup = upstream.posts()
        assert len(posts) == 16
        for request_id in request_ids:
            matching_posts = [post for post in posts if post.request_id == request_id]
            assert_attempts(matching_posts, request_id, "unavailable", "success")
        assert_attempts(
            (followup_primary, followup_backup), followup.headers["x-request-id"], "unavailable", "success"
        )
        assert followup_primary.connection_id in {post.connection_id for post in posts}

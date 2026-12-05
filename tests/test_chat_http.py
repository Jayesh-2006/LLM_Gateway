import asyncio
import socket
import time
from contextlib import contextmanager
from threading import Thread

import httpx
import pytest
import uvicorn
from openai import OpenAI, RateLimitError
from pydantic import ValidationError

from llm_gateway.security.auth import AuthenticatedClient, authenticate_client
from llm_gateway.config import Settings
from llm_gateway.main import create_app
from mock_upstream import RAW_UPSTREAM_SECRET, mock_upstream


CHAT = {
    "model": "gateway-default",
    "messages": [{"role": "user", "content": "synthetic-client-prompt"}],
}


def regression_app(monkeypatch):
    app = create_app()
    # Provider regressions exercise the gateway after client admission.
    app.dependency_overrides[authenticate_client] = lambda: AuthenticatedClient(id=1, rpm=60, burst=10)
    monkeypatch.setattr("llm_gateway.main.Accounting", lambda *_args: None)
    return app


@contextmanager
def serve_gateway(app):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        server = uvicorn.Server(
            uvicorn.Config(app, log_config=None, access_log=False, ws="none")
        )
        worker = Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started and worker.is_alive() and time.monotonic() < deadline:
                time.sleep(0.01)
            assert server.started, "gateway did not start"
            yield f"http://127.0.0.1:{port}/v1"
        finally:
            server.should_exit = True
            worker.join(timeout=10)
            assert not worker.is_alive(), "gateway did not stop"


@pytest.fixture
def gateway(monkeypatch, allow_rate_limit):
    @contextmanager
    def start(case="success", *, timeout=10.0, model="groq/gateway-mock", alias="gateway-default"):
        with mock_upstream() as upstream, monkeypatch.context() as env:
            env.setenv("LLM_GATEWAY_MODEL_ALIAS", alias)
            env.setenv("LLM_GATEWAY_UPSTREAM_MODEL", model)
            env.setenv("LLM_GATEWAY_UPSTREAM_BASE_URL", upstream.base_url(case))
            env.setenv("LLM_GATEWAY_UPSTREAM_TIMEOUT_SECONDS", str(timeout))
            with serve_gateway(regression_app(env)) as base_url:
                yield base_url, upstream

    return start


def test_direct_http_completion(gateway):
    with gateway(alias="local-demo") as (base_url, upstream):
        payload = {**CHAT, "model": "local-demo", "max_tokens": 31, "temperature": 0.5}
        response = httpx.post(
            f"{base_url}/chat/completions", json=payload, trust_env=False, timeout=20
        )

        assert response.status_code == 200
        assert response.headers["x-request-id"]
        result = response.json()
        assert result["object"] == "chat.completion"
        assert result["model"] == "local-demo"
        assert result["choices"][0]["message"]["role"] == "assistant"
        assert result["choices"][0]["message"]["content"]
        assert result["choices"][0]["finish_reason"] == "stop"
        assert result["usage"] == {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        forwarded = upstream.last_request()
        assert forwarded["max_tokens"] == 31
        assert forwarded["temperature"] == 0.5
        assert upstream.count() == 1


def test_openai_sdk_completion(gateway):
    with gateway() as (base_url, upstream), OpenAI(
        base_url=base_url, api_key="local-test", max_retries=0, timeout=20
    ) as client:
        completion = client.chat.completions.create(**CHAT, stream=False)
        assert completion.model == "gateway-default"
        assert completion.choices[0].message.content
        assert completion.usage.total_tokens == 7
        assert completion._request_id
        assert upstream.count() == 1


@pytest.mark.parametrize("model", ["groq/gateway-mock", "gemini/gemini-2.5-flash"])
def test_sequential_chats_reuse_an_upstream_connection(gateway, model):
    with gateway(model=model) as (base_url, upstream):
        with httpx.Client(trust_env=False, timeout=20) as client:
            responses = [client.post(f"{base_url}/chat/completions", json=CHAT) for _ in range(3)]

        assert [response.status_code for response in responses] == [200, 200, 200]
        request_ids = [response.headers["x-request-id"] for response in responses]
        assert len(set(request_ids)) == 3
        posts = upstream.posts()
        assert [post.request_id for post in posts] == request_ids
        assert [post.attempt_id for post in posts] == [f"{request_id}-1" for request_id in request_ids]
        assert len({post.connection_id for post in posts}) == 1


def test_gateway_shutdown_closes_idle_upstream_connection(monkeypatch, allow_rate_limit):
    with mock_upstream() as upstream:
        monkeypatch.setenv("LLM_GATEWAY_UPSTREAM_BASE_URL", upstream.base_url("keepalive"))
        with serve_gateway(regression_app(monkeypatch)) as base_url:
            response = httpx.post(f"{base_url}/chat/completions", json=CHAT, trust_env=False, timeout=20)
            assert response.status_code == 200
            assert not upstream.wait_for_disconnect("keepalive", timeout=0.1)

        # Keep the mock running after gateway shutdown to see EOF from the gateway.
        assert upstream.wait_for_disconnect("keepalive")


@pytest.mark.parametrize(
    "changes, status, code",
    [
        ({"model": "unknown"}, 404, "model_not_found"),
        ({"messages": []}, 400, "invalid_request"),
        ({"messages": [{"role": "tool", "content": "synthetic-client-prompt"}]}, 400, "invalid_request"),
        ({"messages": [{"role": "user", "content": [{"type": "text", "text": "input"}]}]}, 400, "invalid_request"),
        ({"max_tokens": 5000}, 400, "invalid_request"),
        ({"temperature": "0.5"}, 400, "invalid_request"),
        ({"stream": True}, 400, "invalid_request"),
        ({"tools": []}, 400, "invalid_request"),
        ({"api_base": "http://127.0.0.1:1"}, 400, "invalid_request"),
    ],
)
def test_invalid_requests_never_dispatch(gateway, changes, status, code):
    with gateway() as (base_url, upstream):
        response = httpx.post(
            f"{base_url}/chat/completions", json={**CHAT, **changes}, trust_env=False
        )
        assert response.status_code == status
        assert response.headers["x-request-id"]
        assert response.json()["error"]["code"] == code
        assert "synthetic-client-prompt" not in response.text
        assert upstream.count() == 0


def test_malformed_request_json(gateway):
    with gateway() as (base_url, upstream):
        response = httpx.post(
            f"{base_url}/chat/completions",
            content=b'{"messages": "synthetic-client-prompt"',
            headers={"Content-Type": "application/json"},
            trust_env=False,
        )
        assert response.status_code == 400
        assert "synthetic-client-prompt" not in response.text
        assert upstream.count() == 0


@pytest.mark.parametrize(
    "case, status",
    [
        ("throttle", 429),
        ("unavailable", 503),
        ("timeout", 504),
        ("malformed-json", 502),
        ("malformed-shape", 502),
    ],
)
def test_upstream_failures_are_sanitized(gateway, case, status, caplog, capsys):
    timeout = 2.0 if case == "timeout" else 10.0
    with gateway(case, timeout=timeout) as (base_url, upstream):
        response = httpx.post(
            f"{base_url}/chat/completions", json=CHAT, trust_env=False, timeout=20
        )
        assert response.status_code == status
        assert response.headers["x-request-id"]
        assert set(response.json()["error"]) == {"type", "message", "param", "code"}
        assert upstream.count(case) == 1

    captured = capsys.readouterr()
    for private_value in (RAW_UPSTREAM_SECRET, "synthetic-client-prompt"):
        assert private_value not in response.text
        assert private_value not in caplog.text
        assert private_value not in captured.out + captured.err


def test_openai_sdk_reads_normalized_429(gateway):
    with gateway("throttle") as (base_url, upstream), OpenAI(
        base_url=base_url, api_key="local-test", max_retries=0, timeout=20
    ) as client:
        with pytest.raises(RateLimitError) as error:
            client.chat.completions.create(**CHAT)
        assert error.value.status_code == 429
        assert error.value.request_id
        assert RAW_UPSTREAM_SECRET not in str(error.value)
        assert upstream.count("throttle") == 1


def test_missing_usage_is_explicit(gateway):
    with gateway("missing-usage") as (base_url, upstream):
        response = httpx.post(
            f"{base_url}/chat/completions", json=CHAT, trust_env=False, timeout=20
        )
        assert response.status_code == 200
        assert response.json()["usage"] is None
        assert upstream.count("missing-usage") == 1


def test_concurrent_http_requests_have_independent_attempts(gateway):
    async def send_requests(url):
        async with httpx.AsyncClient(trust_env=False, timeout=20) as client:
            return await asyncio.gather(*(client.post(url, json=CHAT) for _ in range(8)))

    with gateway() as (base_url, upstream):
        responses = asyncio.run(send_requests(f"{base_url}/chat/completions"))
        assert all(response.status_code == 200 for response in responses)
        assert len({response.headers["x-request-id"] for response in responses}) == 8
        assert upstream.count() == 8


def test_client_disconnect_closes_upstream_exchange(gateway):
    async def disconnect(url, upstream):
        async with httpx.AsyncClient(trust_env=False, timeout=20) as client:
            request = asyncio.create_task(client.post(url, json=CHAT))
            try:
                assert await asyncio.to_thread(upstream.wait_for_request, "timeout")
            finally:
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request

    with gateway("timeout", timeout=20) as (base_url, upstream):
        asyncio.run(disconnect(f"{base_url}/chat/completions", upstream))
        assert upstream.wait_for_disconnect("timeout", timeout=5)
        assert upstream.count("timeout") == 1


def test_external_upstream_rejected_before_startup(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LLM_GATEWAY_UPSTREAM_BASE_URL", "https://example.com/v1")
    with pytest.raises(ValidationError, match="local HTTP mock URL"):
        Settings()


def test_length_finish_is_explicit(gateway):
    with gateway("truncated") as (base_url, upstream):
        response = httpx.post(
            f"{base_url}/chat/completions", json=CHAT, trust_env=False, timeout=20
        )
        assert response.status_code == 200
        assert response.json()["choices"][0]["finish_reason"] == "length"
        assert upstream.count("truncated") == 1


def test_gemini_continuation_is_rejected_through_the_gateway(gateway):
    with gateway("continuation", model="gemini/gemini-2.5-flash") as (base_url, upstream):
        response = httpx.post(
            f"{base_url}/chat/completions", json=CHAT, trust_env=False, timeout=20
        )
        assert response.status_code == 502
        assert response.json()["error"]["code"] == "upstream_invalid_response"
        assert upstream.count("continuation") == 1

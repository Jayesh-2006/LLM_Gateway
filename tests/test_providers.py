"""Provider dispatch checks without external model traffic."""

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from pydantic import ValidationError

from llm_gateway.config import Deployment, Settings
from llm_gateway.contracts import ChatRequest, MAX_BODY_BYTES
from llm_gateway.providers import adapter
from llm_gateway.providers.adapter import UpstreamError, complete
from llm_gateway.providers.routing import complete_chat

MOCK_CONTENT = "Hello from the local mock."
USAGE = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
CHAT = [{"role": "user", "content": "synthetic request"}]
KEY_ENV = "LLM_GATEWAY_PROVIDER_TEST_KEY"
PROVIDER_KEY = "sk-ant-synthetic-provider-key"
PROVIDER_CASES = [
    ("openai/gpt-4o-mini", "https://api.openai.com/v1", "/v1/chat/completions"),
    ("anthropic/claude-sonnet-4-5-20250929", "https://api.anthropic.com", "/v1/messages"),
    ("mistral/mistral-small-latest", "https://api.mistral.ai/v1", "/v1/chat/completions"),
    ("gemini/gemini-2.5-flash", "https://generativelanguage.googleapis.com/v1beta", "/v1beta/models/gemini-2.5-flash:generateContent"),
    ("groq/llama-3.1-8b-instant", "https://api.groq.com/openai/v1", "/openai/v1/chat/completions"),
]


def chat_reply(content, *, reason="stop", tool_calls=None):
    message = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-synthetic", "object": "chat.completion", "created": 1, "model": "model",
        "choices": [{"index": 0, "message": message, "finish_reason": reason}], "usage": USAGE,
    }


def wire_json(payload, status=200):
    return httpx.Response(
        status, headers={"content-type": "application/json"},
        stream=httpx.ByteStream(json.dumps(payload).encode()),
    )


def provider_reply(provider):
    if provider == "anthropic":
        return {
            "type": "message", "id": "msg_synthetic", "model": "claude-sonnet-4-5-20250929",
            "role": "assistant", "stop_reason": "end_turn", "stop_sequence": None,
            "content": [{"type": "text", "text": MOCK_CONTENT}],
            "usage": {
                "input_tokens": 5, "output_tokens": 2, "service_tier": "standard", "speed": "standard",
                "cache_creation_input_tokens": None, "cache_read_input_tokens": None,
            },
        }
    if provider == "gemini":
        return {
            "candidates": [{
                "content": {"role": "model", "parts": [{"text": MOCK_CONTENT}]},
                "finishReason": "STOP",
            }],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7},
        }
    return chat_reply(MOCK_CONTENT)


def setup_deployment(model, base, **kwargs):
    if base.startswith("https"):
        kwargs |= {"api_key_env": KEY_ENV, "max_input_tokens": 4096}
    return Deployment(name="provider", model=model, base_url=base, **kwargs)



def call(deployment, transport, messages=CHAT, **options):
    body = ChatRequest(model="alias", messages=messages, **options)
    return asyncio.run(complete(deployment, body, timeout=10, transport=transport))


@pytest.mark.parametrize("model,base,path", PROVIDER_CASES)
def test_one_guarded_post_matches_provider_contract(monkeypatch, model, base, path):
    seen = []
    monkeypatch.setenv(KEY_ENV, PROVIDER_KEY)
    deployment = setup_deployment(model, base)

    def mock(request):
        seen.append(request)
        payload = provider_reply(deployment.provider)
        return wire_json(payload)

    result = call(deployment, httpx.MockTransport(mock))
    assert result["model"] == "alias"
    assert result["choices"][0]["message"]["content"] == MOCK_CONTENT
    assert result["usage"]["total_tokens"] == 7
    request, = seen
    assert (request.method, request.url.path, request.url.host, request.url.scheme) == (
        "POST", path, deployment.base_url.host, deployment.base_url.scheme,
    )
    if deployment.provider == "gemini":
        assert request.url.params.get("key") == PROVIDER_KEY or request.headers["x-goog-api-key"] == PROVIDER_KEY
    elif deployment.provider == "anthropic":
        assert request.headers["x-api-key"] == PROVIDER_KEY
    else:
        assert request.headers["authorization"] == f"Bearer {PROVIDER_KEY}"


def test_alias_order_and_access():
    settings = Settings(
        deployments=[
            dict(name="a", model="groq/mock", base_url="http://127.0.0.1/v1"),
            dict(name="b", model="gemini/mock", base_url="http://127.0.0.1/v1"),
        ],
        model_aliases={"private": {"deployments": ["b", "a"], "client_ids": [1]}},
    )
    assert [d.name for d in settings.resolve_alias("private", 1)] == ["b", "a"]
    assert not settings.resolve_alias("private", 2)
    assert not settings.resolve_alias("missing", 1)
    with pytest.raises(ValidationError):
        Settings(model_aliases={"bad": {"deployments": ["missing"]}})


def test_hosted_requires_approved_origin_price_and_mock_transport(monkeypatch):
    model, base, _ = PROVIDER_CASES[0]
    with pytest.raises(ValidationError):
        setup_deployment(model, "https://example.org/v1")
    deployment = setup_deployment(model, base)
    with pytest.raises(ValidationError):
        Settings(deployments=[deployment])
    monkeypatch.setenv(KEY_ENV, PROVIDER_KEY)
    with pytest.raises(UpstreamError, match="disabled"):
        call(deployment, httpx.AsyncBaseTransport())


def test_reject_unsafe_fields():
    for key in ("api_key", "api_base", "base_url", "headers", "extra_headers", "extra_body",
                "timeout", "num_retries", "max_retries", "metadata", "callbacks", "client",
                "custom_llm_provider", "fallbacks", "routing", "stream_options", "user"):
        with pytest.raises(ValidationError):
            ChatRequest(model="alias", messages=CHAT, **{key: "override"})
    for options in (
        {"stream": True}, {"stream": 0}, {"n": 2}, {"max_tokens": 4097},
        {"max_tokens": 10, "max_completion_tokens": 10},
        {"tools": [{"type": "web_search"}]}, {"tool_choice": {"type": "code_interpreter"}},
        {"response_format": {"type": "audio"}},
    ):
        with pytest.raises(ValidationError):
            ChatRequest(model="alias", messages=CHAT, **options)
    for part in (
        {"type": "image_url", "image_url": {"url": "https://example.org/image"}},
        {"type": "file", "file": {"file_id": "file-1"}},
        {"type": "text", "text": "hello", "input_audio": {}},
        {"type": "text", "text": "data:audio/wav;base64,AA=="},
    ):
        with pytest.raises(ValidationError):
            ChatRequest(model="alias", messages=[{"role": "user", "content": [part]}])
    with pytest.raises(ValueError, match="too large"):
        ChatRequest.parse_body(b" " * (MAX_BODY_BYTES + 1))


def test_deployment_limit_and_unsupported_parameter():
    deployment = setup_deployment("gemini/mock", "http://127.0.0.1/v1", max_output_tokens=32)
    with pytest.raises(ValueError, match="ceiling"):
        call(deployment, httpx.MockTransport(None), max_completion_tokens=33)
    with pytest.raises(ValueError, match="Unsupported"):
        call(deployment, httpx.MockTransport(None), max_tokens=32, logit_bias={"1": 1})


def test_function_round_trip(monkeypatch):
    deployment = setup_deployment("groq/mock", "http://127.0.0.1/v1")
    tools = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
    tool_call = {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": "{}"}}
    requests = []
    arguments = []
    sdk_call = adapter.litellm.acompletion

    async def capture(**kwargs):
        arguments.append(kwargs)
        return await sdk_call(**kwargs)

    monkeypatch.setattr(adapter.litellm, "acompletion", capture)

    def mock(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            reply = chat_reply(None, reason="tool_calls", tool_calls=[tool_call])
            reply["provider_specific_fields"] = {"private": "internal"}
            return wire_json(reply)
        return wire_json(chat_reply("Sunny"))

    transport = httpx.MockTransport(mock)
    result = call(deployment, transport, tools=tools, tool_choice="auto", temperature=0.2, top_p=0.9)
    assert requests[0]["tools"] == tools
    assert requests[0]["temperature"] == 0.2 and requests[0]["top_p"] == 0.9
    assert requests[0]["tool_choice"] == "auto"
    choice = result["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["content"] is None
    assert choice["message"]["tool_calls"] == [tool_call]
    assert "internal" not in json.dumps(result)
    messages = [*CHAT, choice["message"], {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}]
    result = call(deployment, transport, messages=messages, tools=tools)
    assert arguments[1]["messages"][1]["content"] is None
    assert arguments[1]["api_key"] == "loopback-only"
    assert arguments[1]["api_base"] == "http://127.0.0.1/v1"
    assert arguments[1]["timeout"] == 10
    assert arguments[1]["max_retries"] == arguments[1]["num_retries"] == 0
    assert arguments[1]["stream"] is False
    sent = requests[1]["messages"]
    assert sent[1].get("content") is None and sent[1]["tool_calls"] == [tool_call]
    assert sent[2] == messages[2]
    assert result["choices"][0]["message"]["content"] == "Sunny"


@pytest.mark.parametrize("model", ["groq/openai/gpt-oss-120b", "gemini/gemini-2.5-flash"])
def test_structured_output(model):
    deployment = setup_deployment(model, "http://127.0.0.1/v1")
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    fmt = {"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}}

    sent = []

    def mock(request):
        sent.append(json.loads(request.content))
        reply = provider_reply(deployment.provider)
        if deployment.provider == "gemini":
            reply["candidates"][0]["content"]["parts"][0]["text"] = '{"answer":"yes"}'
        else:
            reply["choices"][0]["message"]["content"] = '{"answer":"yes"}'
        return wire_json(reply)

    result = call(deployment, httpx.MockTransport(mock), response_format=fmt)
    if deployment.provider == "gemini":
        assert "answer" in str(sent[0]["generationConfig"])
    else:
        assert sent[0]["response_format"] == fmt
    assert result["choices"][0]["message"]["content"] == '{"answer":"yes"}'


def test_gemini_function_round_trip():
    deployment = setup_deployment("gemini/gemini-2.5-flash", "http://127.0.0.1/v1")
    tools = [{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]
    requests = []

    def mock(request):
        requests.append(json.loads(request.content))
        reply = provider_reply("gemini")
        if len(requests) == 1:
            reply["candidates"][0]["content"]["parts"] = [
                {"functionCall": {"name": "weather", "args": {}, "id": "call_2"}}
            ]
        return wire_json(reply)

    transport = httpx.MockTransport(mock)
    result = call(deployment, transport, tools=tools)
    choice = result["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    message = choice["message"]
    assert message["tool_calls"][0]["id"] == "call_2"
    messages = [*CHAT, message, {"role": "tool", "tool_call_id": "call_2", "content": "Sunny"}]
    call(deployment, transport, messages=messages, tools=tools)
    assert "weather" in str(requests[0]["tools"])
    response = requests[1]["contents"][-1]["parts"][0]["function_response"]
    assert response["name"] == "weather"
    assert response["response"]["content"] == "Sunny"


@pytest.mark.parametrize("stage", [
    "sdk_prepare", "response_headers", "response_body", "sdk_normalization", "sdk_cleanup",
])
def test_timeout_diagnostics_are_credential_free(monkeypatch, caplog, stage):
    deployment = setup_deployment("gemini/gemini-3.1-flash-lite", "http://127.0.0.1:9000/v1")
    settings = Settings(
        _env_file=None, deployments=[deployment], model_alias="alias",
        upstream_timeout_seconds=0.1, total_timeout_seconds=0.2,
    )
    body = ChatRequest(model="alias", messages=CHAT)
    account = SimpleNamespace(
        client_id=1, request_id="a" * 32, reserve=AsyncMock(return_value="reservation"), settle=AsyncMock(),
    )

    class StalledBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"private":"response-secret"}'
            await asyncio.Event().wait()

    async def mock(request):
        if stage == "response_headers":
            raise httpx.ReadTimeout("raw-error-secret", request=request)
        if stage == "response_body":
            return httpx.Response(200, stream=StalledBody())
        return wire_json(provider_reply("gemini"))

    async def sdk(**kwargs):
        if stage == "sdk_prepare":
            await asyncio.Event().wait()
        await kwargs["client"].client.post(
            "http://127.0.0.1:9000/v1", headers={"Authorization": "Bearer fixture-secret"},
        )
        if stage == "sdk_cleanup":
            return adapter.litellm.ModelResponse(**chat_reply(MOCK_CONTENT))
        await asyncio.Event().wait()

    async def stalled_close(self):
        await asyncio.Event().wait()

    if stage == "sdk_cleanup":
        monkeypatch.setattr(adapter.AsyncHTTPHandler, "close", stalled_close)
    monkeypatch.setattr(adapter.litellm, "acompletion", sdk)
    with caplog.at_level(logging.WARNING, logger="uvicorn.error"), pytest.raises(UpstreamError) as caught:
        asyncio.run(complete_chat(
            settings=settings, body=body, accounting=account, transport=httpx.MockTransport(mock),
            disconnected=AsyncMock(return_value=False),
        ))
    assert caught.value.status_code == 504
    events = [json.loads(r.message) for r in caplog.records if r.name == "uvicorn.error"]
    event, = events
    assert event["event"] == "upstream_timeout" and event["stage"] == stage
    assert event["request_id"] == account.request_id and event["attempt_id"] == account.request_id + "-1"
    assert event["provider"] == "gemini"
    milestones = [event[k] for k in ("handoff_ms", "headers_ms", "body_ms", "sdk_ms")]
    completed = [ms for ms in milestones if ms is not None]
    assert len(completed) == [
        "sdk_prepare", "response_headers", "response_body", "sdk_normalization", "sdk_cleanup",
    ].index(stage)
    assert completed == sorted(completed) and all(0 <= ms <= event["elapsed_ms"] for ms in completed)
    for value in ("fixture-secret", "response-secret", "raw-error-secret", CHAT[0]["content"], "loopback-only"):
        assert value not in caplog.text
    account.settle.assert_awaited_once()
    assert account.settle.await_args.kwargs["dispatched"] == (stage != "sdk_prepare")

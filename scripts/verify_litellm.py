# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["httpx", "litellm==1.112.1"]
# ///
"""Exercise the LiteLLM SDK against loopback HTTP with disposable credentials."""

import asyncio
import json
import os
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

os.environ["LITELLM_OFFLINE_MODE"] = "true"
os.environ["LITELLM_TELEMETRY"] = "False"
os.environ["NO_PROXY"] = "127.0.0.1"

import httpx
import litellm
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler


litellm.suppress_debug_info = True


class OneRequestTransport(httpx.AsyncHTTPTransport):
    def __init__(self, port):
        super().__init__(retries=0, trust_env=False)
        self.port = port
        self.dispatched = 0

    async def handle_async_request(self, request):
        if (request.url.host, request.url.port) != ("127.0.0.1", self.port):
            raise RuntimeError("Probe requests must stay on the loopback server")
        if self.dispatched:
            raise RuntimeError("A second transport dispatch was blocked")
        self.dispatched += 1
        return await super().handle_async_request(request)


def completion_body(provider, include_usage):
    if provider == "gemini":
        body = {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": "ok"}]},
                    "finishReason": "STOP",
                }
            ]
        }
        if include_usage:
            body["usageMetadata"] = {
                "promptTokenCount": 5,
                "candidatesTokenCount": 2,
                "totalTokenCount": 7,
            }
        return body

    body = {
        "id": "chatcmpl-local",
        "object": "chat.completion",
        "created": 1,
        "model": "llama-3.1-8b-instant",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
    }
    if include_usage:
        body["usage"] = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    return body


class MockProvider(BaseHTTPRequestHandler):
    counts = Counter()

    def log_message(self, *_args):
        pass

    def do_POST(self):
        provider, scenario, *_ = self.path.split("/")[1:]
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.counts[provider, scenario] += 1
        if scenario == "timeout":
            time.sleep(1)

        status = {"redirect": 307, "throttle": 429, "unavailable": 503}.get(scenario, 200)
        body = completion_body(provider, include_usage=scenario != "no-usage")
        if status != 200:
            body = {"error": {"code": status, "message": "synthetic upstream error"}}
        payload = json.dumps(body).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            if status == 307:
                self.send_header("Location", f"/{provider}/redirect-target")
            if status == 429:
                self.send_header("Retry-After", "1")
            self.end_headers()
            self.wfile.write(payload)
        except ConnectionError:
            pass


async def verify(port):
    models = {
        "gemini": "gemini/gemini-2.5-flash",
        "groq": "groq/llama-3.1-8b-instant",
    }
    scenarios = {
        "success": None,
        "no-usage": None,
        "redirect": 307,
        "throttle": 429,
        "unavailable": 503,
        "timeout": None,
    }
    for provider, model in models.items():
        for scenario, expected_status in scenarios.items():
            timeout = 0.3 if scenario == "timeout" else 5.0
            transport = OneRequestTransport(port)
            client = AsyncHTTPHandler(transport=transport, follow_redirects=False, timeout=timeout)
            try:
                response = await litellm.acompletion(
                    model=model,
                    messages=[{"role": "user", "content": "synthetic probe"}],
                    api_base=f"http://127.0.0.1:{port}/{provider}/{scenario}",
                    api_key="loopback-only",
                    stream=False,
                    num_retries=0,
                    max_retries=0,
                    timeout=timeout,
                    client=client,
                )
            except Exception as error:
                if scenario == "timeout":
                    assert isinstance(error, litellm.Timeout), type(error)
                elif scenario == "no-usage" and provider == "gemini":
                    assert isinstance(error, litellm.BadRequestError), type(error)
                    assert "usageMetadata" in str(error)
                elif scenario == "redirect":
                    assert isinstance(error, (litellm.APIError, litellm.APIConnectionError)), type(error)
                elif expected_status is not None:
                    assert error.status_code == expected_status, type(error)
                else:
                    raise
                outcome = type(error).__name__
                if expected_status == 429:
                    headers = getattr(getattr(error, "response", None), "headers", {})
                    outcome += f" (Retry-After={headers.get('retry-after')})"
            else:
                assert scenario in {"success", "no-usage"}, scenario
                assert response.choices[0].message.content == "ok"
                usage = getattr(response, "usage", None)
                if scenario == "success":
                    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens) == (5, 2, 7)
                outcome = (
                    "usage absent" if usage is None else
                    f"usage={usage.prompt_tokens}/{usage.completion_tokens}/{usage.total_tokens}"
                )
            finally:
                await client.close()
            assert transport.dispatched == 1
            assert MockProvider.counts[provider, scenario] == 1, MockProvider.counts
            assert MockProvider.counts[provider, "redirect-target"] == 0
            print(f"{provider} {scenario}: one POST; {outcome}")


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), MockProvider) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            asyncio.run(verify(server.server_port))
        finally:
            server.shutdown()
            thread.join()

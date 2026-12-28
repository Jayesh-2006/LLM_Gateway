"""Deterministic Groq-style and Gemini HTTP fixtures."""

import argparse
import json
import select
import socket
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Event, Thread
from time import monotonic
from urllib.parse import urlsplit


RAW_UPSTREAM_SECRET = "synthetic-upstream-secret"
MOCK_CONTENT = "Hello from the local mock."
_HTTP_FAILURES = {
    "throttle": 429,
    "unavailable": 503,
    "unavailable-with-usage": 503,
    "unavailable-hung-body": 503,
    "bad-request": 400,
    "server-error": 500,
    "redirect": 307,
}


@dataclass(frozen=True)
class ObservedPost:
    case: str
    path: str
    request_id: str | None
    attempt_id: str | None
    connection_id: int


class MockUpstream(ThreadingHTTPServer):
    def __init__(self, port):
        super().__init__(("127.0.0.1", port), MockRequestHandler)
        self._requests = Counter()
        self._latest_request = {}
        self._posts: list[ObservedPost] = []
        self._disconnects = Counter()
        self._connections = 0
        self._changes = Condition()
        self.stopping = Event()

    def base_url(self, case="success"):
        return f"http://127.0.0.1:{self.server_port}/{case}/v1"

    def count(self, case="success"):
        with self._changes:
            return self._requests[case]

    def last_request(self, case="success"):
        with self._changes:
            return self._latest_request[case]

    def posts(self):
        with self._changes:
            return tuple(self._posts)

    def record_connection(self):
        with self._changes:
            self._connections += 1
            return self._connections

    def wait_for_request(self, case, timeout=5):
        with self._changes:
            return self._changes.wait_for(lambda: self._requests[case] > 0, timeout)

    def wait_for_disconnect(self, case, timeout=5):
        with self._changes:
            return self._changes.wait_for(lambda: self._disconnects[case] > 0, timeout)

    def record_request(self, post, request):
        with self._changes:
            self._requests[post.case] += 1
            self._latest_request[post.case] = request
            self._posts.append(post)
            self._changes.notify_all()

    def record_disconnect(self, case):
        with self._changes:
            self._disconnects[case] += 1
            self._changes.notify_all()


def _groq_reply(case):
    reply = {
        "id": "chatcmpl-loopback",
        "object": "chat.completion",
        "created": 1,
        "model": "llama-3.1-8b-instant",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": MOCK_CONTENT},
                "finish_reason": "length" if case == "truncated" else "stop",
            }
        ],
    }
    if case != "missing-usage":
        reply["usage"] = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
    if case == "excess-usage":
        reply["usage"] = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
    if case == "mismatched-usage-total":
        reply["usage"] = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 8}
    if case == "malformed-shape":
        del reply["id"]
        del reply["choices"][0]["message"]["role"]
    return reply


def _gemini_reply(case, request):
    candidate = {
        "content": {"role": "model", "parts": [{"text": MOCK_CONTENT}]},
        "finishReason": "MAX_TOKENS" if case == "truncated" else "STOP",
    }
    if case == "continuation" and "continuationToken" not in request:
        candidate["finishReason"] = "CONTINUATION"
        candidate["continuationToken"] = "test-only-continuation"
    reply = {"candidates": [candidate]}
    if case != "missing-usage":
        reply["usageMetadata"] = {
            "promptTokenCount": 5,
            "candidatesTokenCount": 2,
            "totalTokenCount": 7,
        }
    return reply


class MockRequestHandler(BaseHTTPRequestHandler):
    server: MockUpstream
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        self.connection_id = self.server.record_connection()

    def log_message(self, *_args):
        pass

    def do_POST(self):
        path = urlsplit(self.path).path
        case = path.split("/")[1]
        raw_request = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        request = json.loads(raw_request)
        self.server.record_request(
            ObservedPost(
                case, path, self.headers.get("X-Request-ID"), self.headers.get("X-Attempt-ID"),
                self.connection_id,
            ),
            request,
        )
        if case == "timeout":
            self._wait_for_disconnect(case)
            return
        if case == "dropped":
            self.close_connection = True
            return

        status = _HTTP_FAILURES.get(case, 200)
        if status != 200:
            payload = {"error": {"code": status, "message": RAW_UPSTREAM_SECRET}}
            if case == "unavailable-with-usage":
                payload["usage"] = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        elif ":generateContent" in self.path:
            payload = _gemini_reply(case, request)
        else:
            payload = _groq_reply(case)

        body = json.dumps(payload).encode("utf-8")
        if case == "malformed-json":
            body = b"{unparseable: " + RAW_UPSTREAM_SECRET.encode()
        self._send(status, body, headers_only=(case == "unavailable-hung-body"))
        if case in {"keepalive", "unavailable-hung-body"}:
            self._wait_for_disconnect(case)

    def _send(self, status, body, *, headers_only=False):
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if status == 307:
                self.send_header("Location", "/redirect-target/v1/chat/completions")
            if status == 429:
                self.send_header("Retry-After", "1")
            self.end_headers()
            if not headers_only:
                self.wfile.write(body)
        except ConnectionError:
            pass

    def _wait_for_disconnect(self, case):
        # Observe the peer close on a held response or an otherwise idle connection.
        self.close_connection = True
        deadline = monotonic() + 20
        while not self.server.stopping.is_set() and monotonic() < deadline:
            readable, _, _ = select.select([self.connection], [], [], 0.05)
            if not readable:
                continue
            try:
                if self.connection.recv(1, socket.MSG_PEEK):
                    return
            except ConnectionError:
                pass
            self.server.record_disconnect(case)
            return


@contextmanager
def mock_upstream(port=0):
    with MockUpstream(port) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        worker.start()
        try:
            yield server
        finally:
            server.stopping.set()
            server.shutdown()
            worker.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Start a local LLM mock upstream.")
    parser.add_argument("--port", type=int, default=9000)
    with MockUpstream(parser.parse_args().port) as upstream:
        print(f"Mock upstream listening at {upstream.base_url()}", flush=True)
        try:
            upstream.serve_forever()
        except KeyboardInterrupt:
            upstream.stopping.set()

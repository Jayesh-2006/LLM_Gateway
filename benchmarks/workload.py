"""Locust closed-loop chat workload, used by the benchmark runner."""

import math
import os
import time
from collections import Counter
from statistics import fmean
from urllib.parse import urlsplit

import gevent
from gevent.event import Event

# FastHttpUser uses gevent for its own HTTP connections.
os.environ.setdefault("LOCUST_SKIP_MONKEY_PATCH", "1")

from locust import FastHttpUser, task
from locust.env import Environment
from locust.exception import StopUser


_REJECTIONS = {"client_rate_limited", "budget_exhausted", "budget_unpriceable"}
_GATEWAY_ERRORS = _REJECTIONS | {
    "accounting_unavailable", "authentication_unavailable", "rate_limiter_unavailable",
    "upstream_timeout", "upstream_unavailable", "upstream_rate_limited",
}
_USAGE = {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
_DRAIN_TIMEOUT = 40


def _latency_summary(latencies: list[float]) -> dict[str, float | None]:
    if not latencies:
        return dict.fromkeys(("mean", "p50", "p95", "p99"))
    ordered = sorted(latencies)
    return {
        "mean": fmean(ordered),
        **{f"p{pct}": ordered[math.ceil(len(ordered) * pct / 100) - 1] for pct in (50, 95, 99)},
    }


def _outcome(response, model: str) -> str:
    if not response.status_code:
        return "transport_error"
    if response.status_code in {200, 429, 503, 504}:
        try:
            body = response.json()
            if response.status_code == 200:
                usage = body["usage"]
                choice = body["choices"][0]
                if body["model"] == model and choice["finish_reason"] == "stop" and all(
                    usage[key] == expected for key, expected in _USAGE.items()
                ):
                    return "success"
                return "invalid_completion"
            code = body["error"]["code"]
            if isinstance(code, str) and code in _GATEWAY_ERRORS:
                return code
        except (ValueError, KeyError, TypeError, IndexError):
            if response.status_code == 200:
                return "invalid_completion"
    return f"http_{response.status_code}"


def measure(base_url, model, api_key, users, warmup_seconds, seconds) -> dict:
    """Measure requests started in the fixed window and drain their responses."""
    target = urlsplit(base_url)
    if target.scheme != "http" or target.hostname != "127.0.0.1" or target.username is not None or target.query or target.fragment:
        raise ValueError("Benchmark target must be plain HTTP on 127.0.0.1.")
    if not 1 <= users <= 100 or not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(warmup_seconds) or warmup_seconds < 0:
        raise ValueError("Use 1–100 users, a positive duration and a nonnegative warm-up duration.")

    body = {"model": model, "messages": [{"role": "user", "content": "Benchmark chat."}], "max_tokens": 64}
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    all_status_counts: Counter[str] = Counter()
    all_outcomes: Counter[str] = Counter()
    status_counts: Counter[str] = Counter()
    outcomes: Counter[str] = Counter()
    success_latencies: list[float] = []
    rejection_latencies: list[float] = []
    spawned = Event()
    measure_start = math.inf
    measure_end = math.inf

    class ChatUser(FastHttpUser):
        host = base_url.rstrip("/")
        connection_timeout = 5
        network_timeout = 35

        @task
        def complete(self):
            started = time.perf_counter()
            if started >= measure_end:
                raise StopUser()
            with self.client.post(
                "/v1/chat/completions", json=body, headers=headers, name="chat", allow_redirects=False, catch_response=True,
            ) as response:
                elapsed_ms = (time.perf_counter() - started) * 1000
                status = str(response.status_code or 0)
                outcome = _outcome(response, model)
                if outcome == "success":
                    response.success()
                else:
                    response.failure(outcome)
                all_status_counts[status] += 1
                all_outcomes[outcome] += 1
                if measure_start <= started < measure_end:
                    status_counts[status] += 1
                    outcomes[outcome] += 1
                    if outcome == "success":
                        success_latencies.append(elapsed_ms)
                    elif outcome in _REJECTIONS:
                        rejection_latencies.append(elapsed_ms)

    env = Environment(user_classes=[ChatUser])
    env.events.spawning_complete.add_listener(lambda **_: spawned.set())
    runner = env.create_local_runner()
    started_at = time.time()
    started_cpu = time.process_time()
    try:
        runner.start(users, spawn_rate=users)
        if not spawned.wait(timeout=5):
            raise RuntimeError("Locust users did not start within five seconds.")
        gevent.sleep(warmup_seconds)
        measure_start = time.perf_counter()
        measure_end = measure_start + seconds
        gevent.sleep(seconds)
        runner.user_greenlets.join(timeout=_DRAIN_TIMEOUT)
        if runner.user_count or runner.exceptions:
            raise RuntimeError("Locust users failed to finish the workload.")
        drain_seconds = max(0, time.perf_counter() - measure_end)
    finally:
        runner.quit()
    ended_at = time.time()

    requests = status_counts.total()
    successful = outcomes["success"]
    rejections = len(rejection_latencies)
    return {
        "started_at_unix": started_at,
        "ended_at_unix": ended_at,
        "duration_seconds": seconds,
        "generator_cpu_seconds": time.process_time() - started_cpu,
        "drain_seconds": drain_seconds,
        "requests": requests,
        "successful_requests": successful,
        "requests_per_second": requests / seconds,
        "successful_requests_per_second": successful / seconds,
        "error_rate": (requests - successful - rejections) / requests if requests else 0,
        "rejection_rate": rejections / requests if requests else 0,
        "status_counts": dict(status_counts),
        "error_counts": {code: count for code, count in outcomes.items() if code != "success"},
        "success_latency_ms": _latency_summary(success_latencies),
        "rejection_latency_ms": _latency_summary(rejection_latencies),
        "all_requests": all_status_counts.total(),
        "all_successful_requests": all_outcomes["success"],
        "all_status_counts": dict(all_status_counts),
        "all_error_counts": {code: count for code, count in all_outcomes.items() if code != "success"},
    }

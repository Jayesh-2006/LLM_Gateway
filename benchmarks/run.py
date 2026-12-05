"""Run paired Locust workloads against disposable loopback services."""

import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext, redirect_stderr, redirect_stdout
from datetime import UTC, datetime
import json
from io import StringIO
import math
import os
from pathlib import Path
import platform
import socket
from statistics import mean
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from dotenv import dotenv_values
import httpx
from prometheus_client.parser import text_string_to_metric_families
import psutil
from sqlalchemy.engine import make_url

from llm_gateway.admin import main as admin_main


GATEWAY = "http://127.0.0.1:8001"
MOCK = "http://127.0.0.1:9001"
PROMETHEUS = "http://127.0.0.1:9090"
MODEL = "gateway-mock"
PRICE = {"input_microusd_per_million": 100_000, "output_microusd_per_million": 200_000}
PICOUSD_PER_SUCCESS = 5 * 100_000 + 2 * 200_000


def command(args, *, env=None, input_text=None):
    result = subprocess.run(args, env=env, input=input_text, capture_output=True, text=True, encoding="utf-8")
    if result.returncode:
        # Admin output can contain credentials. Identifiers and exit status suffice here.
        raise RuntimeError(f"{Path(args[0]).name} {args[1]} exited {result.returncode}")
    return result.stdout


def admin(env, *args):
    output = StringIO()
    with patch.dict(os.environ, env), redirect_stdout(output), redirect_stderr(StringIO()):
        status = admin_main(list(map(str, args)))
    if status:
        raise RuntimeError(f"Gateway admin {args[0]} exited {status}")
    return json.loads(output.getvalue())


def wait_for(check, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            if check():
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    raise RuntimeError("Timed out waiting for benchmark service or Prometheus sample")


@contextmanager
def server(args, client, base_url, env, output=None):
    host, port = base_url.removeprefix("http://").split(":")

    def listening():
        with socket.socket() as probe:
            probe.settimeout(0.25)
            return probe.connect_ex((host, int(port))) == 0

    if listening():
        raise RuntimeError(f"Benchmark listener already in use: {base_url}")
    windows_flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with subprocess.Popen(
        [sys.executable, *args], env=env, stdout=output or subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, creationflags=windows_flags,
    ) as process:
        try:
            def ready():
                if process.poll() is not None:
                    raise RuntimeError(f"Benchmark listener exited {process.returncode}: {base_url}")
                return client.get(f"{base_url}/health").is_success

            wait_for(ready, timeout=90)
            listener = next(
                (conn.pid for conn in psutil.net_connections(kind="tcp")
                 if conn.status == "LISTEN" and conn.laddr == (host, int(port))),
                None,
            )
            yield psutil.Process(listener) if listener is not None else None
        finally:
            # The Windows venv launcher can spawn the interpreter as a child.
            if process.poll() is None:
                children = psutil.Process(process.pid).children(recursive=True)
                for child in reversed(children):
                    try:
                        child.terminate()
                    except psutil.NoSuchProcess:
                        pass
            if process.poll() is None:
                process.terminate()
            wait_for(lambda: not listening(), timeout=15)


def compose(*args):
    return command(["docker", "compose", *args])


@contextmanager
def scrape_benchmark_gateway(scratch):
    base_config = Path("monitoring/prometheus/prometheus.yml").read_text()
    target_config = scratch / "prometheus.yml"
    target_config.write_text(base_config.replace(":8000", ":8001").replace("15s", "2s"))
    override = scratch / "compose.yaml"
    mount = {"type": "bind", "source": str(target_config), "target": "/etc/prometheus/prometheus.yml", "read_only": True}
    override.write_text(json.dumps({"services": {"prometheus": {"volumes": [mount]}}}))
    try:
        compose("-f", "compose.yaml", "-f", str(override), "up", "-d", "--pull", "never", "--no-deps", "prometheus")
        yield
    finally:
        compose("up", "-d", "--pull", "never", "--no-deps", "prometheus")


def exposition(http):
    response = http.get(f"{GATEWAY}/metrics").raise_for_status()
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in text_string_to_metric_families(response.text) for sample in family.samples
    }


def resource_sample(process):
    if process is None:
        return None
    cpu = process.cpu_times()
    return {"cpu_seconds": cpu.user + cpu.system, "rss_mib": process.memory_info().rss / 2**20}


def workload(url, key, users, warmup, duration):
    worker = (
        "from benchmarks.workload import measure\n"
        "import json, sys\n"
        "print(json.dumps(measure(**json.load(sys.stdin))))"
    )
    settings = dict(base_url=url, model=MODEL, api_key=key, users=users, warmup_seconds=warmup, seconds=duration)
    return json.loads(command([sys.executable, "-c", worker], input_text=json.dumps(settings)))


def verify_run(result, mock, metric, usage, mode):
    success = result["all_successful_requests"]
    statuses = result["all_status_counts"]
    expected_code = {"rate": "client_rate_limited", "budget": "budget_exhausted"}.get(mode)
    expected_statuses = {"200", "429"} if expected_code else {"200"}
    errors = result["all_error_counts"]
    assert result["requests"] > 0, "measurement window contains no requests"
    for status, count in statuses.items():
        assert metric("requests_total", route="chat", status=status) == count
    assert metric("request_duration_seconds_count", route="chat") == result["all_requests"]
    cost = usage["recorded_cost_picousd"]
    result["ledger_minus_metrics"] = {
        "input_tokens": usage["input_tokens"] - int(metric("tokens_total", direction="input")),
        "output_tokens": usage["output_tokens"] - int(metric("tokens_total", direction="output")),
        "cost_picousd": cost - round(metric("recorded_cost_usd_total") * 10**12),
    }
    assert not any(result["ledger_minus_metrics"].values())
    assert metric("tokens_total", direction="total") == usage["total_tokens"]
    assert metric("rate_limit_rejections_total") == errors.get("client_rate_limited", 0)
    assert metric("budget_rejections_total", reason="exhausted") == errors.get("budget_exhausted", 0)

    attempts = mock["primary_requests"] + mock["backup_requests"]
    mock_successes = attempts - mock["primary_failures"]
    dispatched = metric("upstream_duration_seconds_count", provider="groq")
    outcomes = {
        outcome: metric("upstream_attempts_total", provider="groq", outcome=outcome)
        for outcome in ("success", "explicit_rejection", "ambiguous")
    }
    fallbacks = metric("fallbacks_total", reason="upstream_unavailable")
    priced, remainder = divmod(cost, PICOUSD_PER_SUCCESS)
    # A handoff can fail before the mock sees it, and a priced response can fail during settlement.
    assert not remainder and success <= priced <= mock_successes
    assert usage["input_tokens"] == priced * 5 and usage["output_tokens"] == priced * 2
    assert usage["total_tokens"] == priced * 7
    assert usage["pending_attempts"] + usage["unresolved_attempts"] <= usage["attempts"] - priced
    assert dispatched == sum(outcomes.values())
    assert attempts <= dispatched <= usage["attempts"]
    assert success <= outcomes["success"] <= mock_successes
    assert mock["backup_requests"] <= fallbacks <= outcomes["explicit_rejection"] <= mock["primary_failures"]

    if mode == "budget":
        assert not any(mock.values()) and usage["attempts"] == 0
    if set(statuses) - expected_statuses or set(errors) - ({expected_code} if expected_code else set()):
        return False
    if expected_code:
        assert errors.get(expected_code) == statuses.get("429", 0) > 0
    assert success > 0 or expected_code == "budget_exhausted"
    assert priced == outcomes["success"] == success == mock_successes
    assert outcomes["explicit_rejection"] == mock["primary_failures"] == fallbacks == mock["backup_requests"]
    assert usage["attempts"] == dispatched == attempts
    assert not (usage["pending_attempts"] or usage["unresolved_attempts"])
    return True


def case(http, env, processes, mode, users, warmup, duration):
    mock_process, gateway_process = processes
    key = client_id = None
    if mode != "direct":
        rpm, burst = (30, 3) if mode == "rate" else (60_000, 10_000)
        label = f"Benchmark {mode} {datetime.now(UTC).isoformat()}"
        client_id = admin(env, "create-client", label, "--rpm", rpm, "--burst", burst)["client_id"]
    try:
        if client_id is not None:
            admin(env, "set-budget", client_id, "--monthly-usd", 0 if mode == "budget" else 10)
            key = admin(env, "issue-key", client_id)["api_key"]
        initial = exposition(http) if key else {}
        http.post(f"{MOCK}/stats/reset").raise_for_status()
        process = gateway_process if key else mock_process
        resource_before = resource_sample(process)
        result = workload(GATEWAY if key else MOCK, key, users, warmup, duration)
        resource_after = resource_sample(process)
        if resource_before and resource_after:
            result["server_cpu_seconds"] = resource_after["cpu_seconds"] - resource_before["cpu_seconds"]
            result["server_end_rss_mib"] = resource_after["rss_mib"]
        mock = http.get(f"{MOCK}/stats").raise_for_status().json()
        result["mock"] = mock
        posts = mock["primary_requests"] + mock["backup_requests"]
        assert int(posts > 0) <= mock["tcp_connections"] <= posts
        result["reused_connection_posts"] = posts - mock["tcp_connections"]
        if key is None:
            assert result["all_successful_requests"] == result["all_requests"] == mock["primary_requests"] > 0
        else:
            final = exposition(http)

            def delta(suffix, **labels):
                series = f"llm_gateway_{suffix}", tuple(sorted(labels.items()))
                return final.get(series, 0) - initial.get(series, 0)

            usage = admin(env, "usage", client_id)
            attempt_count = delta("upstream_duration_seconds_count", provider="groq")
            result["gateway_attempt_mean_ms"] = (
                1000 * delta("upstream_duration_seconds_sum", provider="groq") / attempt_count
                if attempt_count else None
            )
            result["accounting"] = {field: usage[field] for field in (
                "attempts", "pending_attempts", "unresolved_attempts", "input_tokens", "output_tokens", "total_tokens",
                "recorded_cost_picousd",
            )}
            result["gateway_attempts"] = attempt_count
            result["expected_outcomes"] = verify_run(result, mock, delta, usage, mode)
            if not result["expected_outcomes"]:
                print(f"{mode} {users} users observed {result['all_error_counts']}", flush=True)
        return result
    finally:
        if client_id is not None:
            admin(env, "disable-client", client_id)


def mock_server(http, env, delay, failure_every):
    return server(
        ["benchmarks/mock.py", "--port", "9001", "--delay-ms", str(delay), "--failure-every", str(failure_every)],
        http, MOCK, env,
    )


def gateway_server(http, env, output=None):
    return server(
        ["-m", "uvicorn", "llm_gateway.main:create_app", "--factory", "--host", "127.0.0.1",
         "--port", "8001", "--workers", "1", "--no-access-log"],
        http, GATEWAY, env, output,
    )


def trace_stats(trace_file):
    decoder = json.JSONDecoder()
    spans = defaultdict(list)
    text = trace_file.read_text(encoding="utf-8")
    offset = 0
    while offset < len(text):
        if text[offset].isspace():
            offset += 1
            continue
        span, offset = decoder.raw_decode(text, offset)
        if span["attributes"].get("gateway.route") == "health":
            continue
        duration = datetime.fromisoformat(span["end_time"]) - datetime.fromisoformat(span["start_time"])
        spans[span["name"]].append(duration.total_seconds() * 1000)
    return {
        name: {"count": len(durations), "mean_ms": mean(durations), "p95_ms": sorted(durations)[math.ceil(0.95 * len(durations)) - 1]}
        for name, durations in spans.items()
    }


def verify_prometheus(http, now):
    selectors = {
        "requests_total": lambda labels: labels.get("route") == "chat",
        "request_duration_seconds_count": lambda labels: labels.get("route") == "chat",
        "upstream_attempts_total": lambda _: True,
        "upstream_duration_seconds_count": lambda _: True,
        "fallbacks_total": lambda _: True,
        "rate_limit_rejections_total": lambda _: True,
        "budget_rejections_total": lambda _: True,
        "tokens_total": lambda _: True,
        "recorded_cost_usd_total": lambda _: True,
    }
    expected = {
        (name, labels): value for (name, labels), value in now.items()
        if name.removeprefix("llm_gateway_") in selectors
        and selectors[name.removeprefix("llm_gateway_")](dict(labels))
    }

    def agrees():
        actual = {}
        for suffix in selectors:
            name = f"llm_gateway_{suffix}"
            result = http.get(f"{PROMETHEUS}/api/v1/query", params={
                "query": name + '{instance="host.docker.internal:8001",job="llm-gateway"}',
            }).raise_for_status().json()["data"]["result"]
            for series in result:
                labels = {key: val for key, val in series["metric"].items() if key not in {"job", "instance", "__name__"}}
                if selectors[suffix](labels):
                    actual[name, tuple(sorted(labels.items()))] = float(series["value"][1])
        return expected.keys() == actual.keys() and all(math.isclose(actual[key], val) for key, val in expected.items())

    wait_for(agrees)
    return {name + str(dict(labels)): value for (name, labels), value in expected.items()}


def environment():
    env = os.environ.copy()
    source = env.get("LLM_GATEWAY_DATABASE_URL") or dotenv_values(".env").get("LLM_GATEWAY_DATABASE_URL")
    if not source:
        raise ValueError("Configure the Compose gateway database URL in .env")
    database = make_url(source)
    if (database.host, database.port, database.drivername) != ("127.0.0.1", 55432, "postgresql+asyncpg"):
        raise ValueError("The benchmark requires gateway Compose PostgreSQL on 127.0.0.1:55432")
    deployments = [
        {"name": "primary", "model": f"groq/{MODEL}", "base_url": f"{MOCK}/v1", "unbilled_statuses": [503]},
        {"name": "backup", "model": f"groq/{MODEL}", "base_url": f"{MOCK}/backup/v1"},
    ]
    env.update(
        LLM_GATEWAY_DATABASE_URL=database.set(database="gateway_benchmark").render_as_string(hide_password=False),
        LLM_GATEWAY_REDIS_URL="redis://127.0.0.1:56379/2",
        LLM_GATEWAY_MODEL_ALIAS=MODEL,
        LLM_GATEWAY_DEPLOYMENTS=json.dumps(deployments),
        LLM_GATEWAY_PRICING=json.dumps({f"groq/{MODEL}": PRICE}),
        LLM_GATEWAY_TRACE_EXPORTER="off",
        LLM_GATEWAY_MAX_ATTEMPTS="2",
        LLM_GATEWAY_UPSTREAM_TIMEOUT_SECONDS="10",
        LLM_GATEWAY_TOTAL_TIMEOUT_SECONDS="20",
    )
    return env


def run(args, http, env, scratch, results, save):
    with_gateway = any(suite != "trace" for suite in args.suite)
    monitor = scrape_benchmark_gateway(scratch) if args.monitor and with_gateway else nullcontext()
    server_context = gateway_server(http, env) if with_gateway else nullcontext()
    with server_context as gateway, monitor:
        if args.monitor and with_gateway:
            wait_for(lambda: any(
                target["health"] == "up" and target["scrapeUrl"] == "http://host.docker.internal:8001/metrics"
                for target in http.get(f"{PROMETHEUS}/api/v1/targets").raise_for_status().json()["data"]["activeTargets"]
            ))
        combinations = []
        if "sweep" in args.suite:
            combinations.append((0, args.users))
        if "delay" in args.suite:
            combinations.extend([(50, [10]), (200, [10, 10]), (500, [10])])
        for delay, concurrency in combinations:
            with mock_server(http, env, delay, 0) as mock:
                for users in concurrency:
                    for mode in ("direct", "gateway"):
                        row = case(http, env, (mock, gateway), mode, users, args.warmup, args.duration)
                        results["runs"].append(dict(row, mode=mode, users=users, delay_ms=delay, failure_every=0))
                        save()
                        print(f"{mode:7} {delay:3} ms {users:3} users: {row['successful_requests_per_second']:.1f} success/s", flush=True)
        faults = (("fallback", 50, 4), ("fallback", 50, 1), ("rate", 0, 0), ("budget", 0, 0))
        for mode, delay, failure in faults if "fault" in args.suite else ():
            with mock_server(http, env, delay, failure) as mock:
                warmup = 0 if mode in {"rate", "budget"} else args.warmup
                row = case(http, env, (mock, gateway), mode, args.fault_users, warmup, args.duration)
                results["runs"].append(dict(row, mode=mode, users=args.fault_users, delay_ms=delay, failure_every=failure))
                save()
                print(f"{mode:7} {delay:3} ms {args.fault_users:3} users: {row['successful_requests_per_second']:.1f} success/s", flush=True)
        if args.monitor and with_gateway:
            results["prometheus"] = verify_prometheus(http, exposition(http))
            save()

    for users in (1, 25) if "trace" in args.suite else ():
        trace_file = scratch / f"trace-{users}.json"
        trace_env = dict(env, LLM_GATEWAY_TRACE_EXPORTER="console")
        with mock_server(http, env, 0, 0) as mock, trace_file.open("wb") as output:
            with gateway_server(http, trace_env, output) as gateway:
                case(http, trace_env, (mock, gateway), "gateway", users, args.warmup, args.duration)
                time.sleep(0.7)
        results["trace_stages"][str(users)] = trace_stats(trace_file)
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, nargs="+", default=[1, 10, 25, 50, 100, 10])
    parser.add_argument("--suite", nargs="+", choices=("sweep", "delay", "fault", "trace"),
                        default=["sweep", "delay", "fault", "trace"])
    parser.add_argument("--fault-users", type=int, default=10)
    parser.add_argument("--warmup", type=float, default=2)
    parser.add_argument("--duration", type=float, default=5)
    parser.add_argument("--monitor", action="store_true", help="Temporarily scrape the benchmark gateway in Compose")
    parser.add_argument("--output", type=Path, default=Path("tmp/benchmark.json"))
    args = parser.parse_args()
    if not 1 <= min(*args.users, args.fault_users) <= max(*args.users, args.fault_users) <= 100:
        parser.error("use between 1 and 100 concurrent users")
    if not math.isfinite(args.duration) or not math.isfinite(args.warmup) or args.warmup < 0 or args.duration <= 0:
        parser.error("duration must be positive and warmup must be nonnegative and finite")
    env = environment()
    command([sys.executable, "-m", "alembic", "upgrade", "head"], env=env)
    results = {
        "started_at": datetime.now(UTC).isoformat(),
        "python": platform.python_version(), "platform": platform.platform(), "workers": 1,
        "warmup_seconds": args.warmup, "duration_seconds": args.duration,
        "runs": [], "trace_stages": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        temporary = args.output.with_suffix(".partial")
        temporary.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary.replace(args.output)

    scratch = Path("tmp").resolve()
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="benchmark-", dir=scratch) as directory:
        with httpx.Client(trust_env=False, timeout=3) as http:
            run(args, http, env, Path(directory), results, save)
    results["ended_at"] = datetime.now(UTC).isoformat()
    save()


if __name__ == "__main__":
    main()

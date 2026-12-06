# LLM Gateway

A centralized API gateway for managing LLM access, request limits, budgets, and provider fallback across client applications.

Applications communicate with a single OpenAI-compatible endpoint and a configured model alias rather than managing upstream integrations independently. The gateway handles access control, usage accounting, and provider selection. The local implementation uses Groq- and Gemini-compatible HTTP mocks through LiteLLM.

## Features

- **Client authentication:** gateway-issued bearer API keys, hashed in PostgreSQL, with issuance and revocation through an admin CLI.
- **Rate limiting:** atomic Redis token buckets enforce per-client request rates and burst limits across all of a client's keys.
- **Budget management:** transactional cost reservations before each upstream attempt, followed by usage-based settlement.
- **Ordered fallback:** configured deployments are attempted in priority order, subject to deadlines, budget, and failure classification.
- **Connection pooling:** a shared HTTPX transport reuses TCP connections across upstream requests.
- **Observability:** structured logs, OpenTelemetry traces, Prometheus metrics, and a provisioned Grafana dashboard.

## System architecture

![System architecture](assets/arch.png)

The gateway is an asynchronous FastAPI application organized as a modular monolith. PostgreSQL stores durable identity and accounting data, Redis maintains rate-limit state, and LiteLLM abstracts provider-specific communication over a shared HTTPX transport.

## Request lifecycle

![Request lifecycle](assets/req_lifecycle.png)

Authentication, request validation, and rate limiting precede upstream dispatch. For every eligible deployment, the gateway reserves estimated cost, executes at most one upstream POST, and records the outcome before returning a completion or considering fallback.

A client request consumes one rate-limit unit, even if it requires multiple upstream attempts. Each attempt has its own financial reservation and usage record.

## Design decisions

| Mechanism | Design |
| --- | --- |
| Rate limiting | An atomic Redis token bucket avoids races between concurrent requests and permits controlled bursts. |
| Budget accounting | A PostgreSQL client-row lock serializes reservation and settlement for that client, accounting for in-flight requests. Ambiguous charges retain a hold for reconciliation. |
| Fallback | Only raw upstream HTTP `429` or `503` responses permit fallback, within the configured attempt and route deadlines. Ambiguous failures are not blindly retried. |
| Dispatch isolation | A per-attempt guard prevents hidden duplicate upstream POSTs. The gateway owns retry and accounting decisions. |
| Connection lifecycle | The application lifespan owns the shared HTTPX transport, enabling keep-alive and closing connections at shutdown. |
| Failure handling | Admission checks fail closed when authorization, rate-limit state, or budget admission cannot be established. |

## Technology stack

| Layer | Technologies |
| --- | --- |
| Application | Python 3.12, FastAPI, Uvicorn, Pydantic |
| Provider integration | LiteLLM, HTTPX |
| Persistence | PostgreSQL, async SQLAlchemy, Alembic |
| Rate limiting | Redis |
| Observability | OpenTelemetry, Prometheus, Grafana |
| Infrastructure | Docker Compose, uv |
| Testing | pytest, Locust |

## Quick start

Requires Python 3.12, [uv](https://docs.astral.sh/uv/), Docker Compose, and PowerShell 7 for the commands below. Run them from the repository root.

### 1. Configure the environment

```powershell
Copy-Item .env.example .env
uv sync --locked
```

Set `POSTGRES_PASSWORD` in `.env` and use the same password in `LLM_GATEWAY_DATABASE_URL` (URL-encoded if necessary). Also set `GRAFANA_ADMIN_PASSWORD`, since Compose resolves variables for the entire file.

### 2. Start PostgreSQL and Redis

```powershell
docker compose up -d postgres redis
docker compose exec -T postgres pg_isready -h 127.0.0.1 -U gateway -d gateway
```

Wait until PostgreSQL accepts connections before continuing.

### 3. Initialize the database and issue a client key

```powershell
uv run --locked alembic upgrade head
$client = uv run --locked python -m llm_gateway.admin create-client 'Local demo' | ConvertFrom-Json
$key = (uv run --locked python -m llm_gateway.admin issue-key $client.client_id | ConvertFrom-Json).api_key
```

Keep this terminal open for the request examples. Treat the issued key as a secret.

### 4. Start the mock upstream and gateway

In a second terminal, run the mock upstream:

```powershell
uv run --locked python tests/mock_upstream.py --port 9000
```

In a third terminal, start the gateway:

```powershell
uv run --locked uvicorn llm_gateway.main:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

The default configuration uses one mock deployment. To exercise fallback, configure `LLM_GATEWAY_DEPLOYMENTS` as an ordered JSON array of deployments containing `name`, `model`, and `base_url`.

### 5. Send a request

Return to the terminal where `$key` was created.

```powershell
$body = @{
    model = 'gateway-default'
    messages = @(@{ role = 'user'; content = 'Hello, gateway' })
} | ConvertTo-Json -Depth 5

Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post `
    -Headers @{ Authorization = "Bearer $key" } -ContentType 'application/json' -Body $body
```

The mock returns a text completion and fixture token usage. No live-provider credentials are required.

## Python client integration

The gateway exposes `POST /v1/chat/completions` using an OpenAI-compatible request and response format. Any HTTP client can call it; no custom gateway SDK is required.

### Using the OpenAI Python SDK

Install the SDK in your client application's Python environment:

```bash
python -m pip install openai
```

Set the gateway-issued key as the environment variable `LLM_GATEWAY_API_KEY`. For the local PowerShell demo, use `$env:LLM_GATEWAY_API_KEY = $key`.

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key=os.environ["LLM_GATEWAY_API_KEY"],
    max_retries=0,
)

response = client.chat.completions.create(
    model="gateway-default",
    messages=[{"role": "user", "content": "Hello, gateway"}],
)

print(response.choices[0].message.content)
```

The SDK sends requests to the configured gateway URL, not to OpenAI's servers. The gateway controls upstream selection. Client-side automatic retries are disabled here to avoid generating additional logical requests during the demo.

### Using a generic HTTP client

The equivalent request can be made without a provider SDK:

```bash
python -m pip install requests
```

```python
import os
import requests

response = requests.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    headers={"Authorization": f"Bearer {os.environ['LLM_GATEWAY_API_KEY']}"},
    json={
        "model": "gateway-default",
        "messages": [{"role": "user", "content": "Hello, gateway"}],
    },
    timeout=60,
)
response.raise_for_status()
print(response.json()["choices"][0]["message"]["content"])
```

Both examples require the running gateway and use the same API contract, authentication, rate limits, and budget controls.

## Administration

The admin CLI manages clients, API keys, request limits, budgets, and usage queries.

```powershell
uv run --locked python -m llm_gateway.admin --help
```

## Observability

```powershell
docker compose up -d prometheus grafana
```

| Endpoint | Purpose |
| --- | --- |
| `http://127.0.0.1:8000/health` | Gateway liveness |
| `http://127.0.0.1:8000/metrics` | Prometheus metrics |
| `http://127.0.0.1:3000` | Grafana dashboard |

On Docker Desktop, open Grafana and sign in as `admin` with the password configured in `.env`. To inspect OpenTelemetry spans, set `LLM_GATEWAY_TRACE_EXPORTER=console` before starting the gateway.

![Grafana dashboard during local fault and admission testing](assets/gateway-dashboard.png)

*Recorded local fault and admission testing, including intentional upstream failures and rate-limit and budget rejections. The error rates shown are not steady-state production measurements.*

Structured JSON logs and traces correlate request and attempt IDs without recording prompts, completions, or credentials. The dashboard exposes request throughput, latency, upstream outcomes, fallback counts, admission rejections, token usage, and recorded cost.

[Dashboard configuration](monitoring/grafana/dashboards/gateway.json)

## Performance evaluation

The following results compare per-attempt connections against a shared keep-alive transport under matched local Locust workloads.

| Concurrent users | Successful requests/s (before → pooled) | p95 latency (before → pooled) | TCP connections / upstream POSTs (before → pooled) |
| ---: | ---: | ---: | ---: |
| 1 | 10.50 → 13.38 | 128.5 → 89.8 ms | 110/110 → 1/144 |
| 10 | 21.38 → 21.88 | 567.6 → 500.0 ms | 263/263 → 2/275 |
| 50 | 20.62 → 21.38 | 3,193.0 → 3,081.5 ms | 271/271 → 2/283 |
| 100 | 22.00 → 20.88 | 6,403.6 → 6,036.6 ms | 299/299 → 2/323 |

At least 1,018 of 1,025 pooled upstream POSTs reused an existing connection (99.3%). Single-user p95 latency fell by 30.1%. Both sweeps recorded zero unexpected errors. Throughput remained approximately 21 successful requests/s from 10 to 100 pooled users, while latency rose under same-client contention. Connection reuse improved latency but did not remove the throughput bottleneck.

**Test conditions:** Windows, one native Uvicorn worker, Docker PostgreSQL and Redis, a zero-delay Groq-compatible HTTP mock, one finite-budget client per concurrency level, four seconds of warm-up and eight seconds of measurement. Latencies cover successful requests; connection counts include warm-up and drain.

### Validation

The recorded full regression passed **104 tests** with local mocks, PostgreSQL, and Redis. Coverage includes concurrent request isolation, connection reuse, timeouts, disconnects, duplicate dispatch prevention, and shutdown cleanup. Separate benchmark cases verified ordered fallback, rate and budget rejections, and reconciliation of mock handoffs with database and metrics totals.

[Benchmark harness](benchmarks/run.py)

## Repository structure

```text
.
├── src/llm_gateway/    # Gateway application
├── migrations/         # Database schema migrations
├── tests/              # Tests and mock upstreams
├── benchmarks/         # Load and performance evaluation
├── monitoring/         # Prometheus and Grafana configuration
├── assets/             # Architecture diagrams and dashboard screenshot
├── compose.yaml        # Local infrastructure services
└── pyproject.toml      # Project configuration and dependencies
```

## Scope and limitations

- One configured model alias and non-streaming text chat completions. Tool calls and multimodal inputs are outside the supported API contract.
- Upstream URLs are restricted to loopback HTTP mocks. Live-provider latency, TLS connection savings, and billing behavior remain unverified.
- Budget reservations depend on estimated usage and configured token prices. Reported cost may exceed the reservation, and ambiguous attempts can require manual reconciliation.
- The performance results describe a single-worker, local, same-client workload; they do not establish production-scale or distributed performance.

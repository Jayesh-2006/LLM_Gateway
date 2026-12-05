# LLM Gateway

LLM Gateway serves an OpenAI-compatible `POST /v1/chat/completions` endpoint for non-streaming text. It gives clients one model alias while the gateway handles provider selection, request limits, and usage accounting. The local demo uses Groq- and Gemini-compatible mock upstreams through the LiteLLM SDK.

## Key features

- **Ordered fallback.** Try configured deployments in order within per-attempt and route deadlines. Only a raw upstream HTTP 429 or 503 can trigger fallback. Each attempt can send at most one upstream POST.
- **Client access and rate limits.** Issue and revoke bearer API keys through the admin CLI. PostgreSQL stores key hashes. An atomic Redis token bucket applies the client's rate and burst limits across all of its keys.
- **Monthly budgets and usage.** Reserve estimated cost in PostgreSQL before each attempt and settle using provider-reported usage when it can be priced. A client-row lock serializes reservation and settlement for that client. Ambiguous charges retain a hold for reconciliation.
- **Connection pooling.** The application lifespan owns a shared HTTPX transport with keep-alive. Each LiteLLM attempt has its own dispatch guard, IDs, and response validation.
- **Observability.** Correlate structured logs and OpenTelemetry spans by request and attempt ID. Scrape Prometheus metrics and view the provisioned Grafana dashboard.

## Architecture

```mermaid
flowchart TD
    Client["OpenAI SDK or HTTP client"] --> API["FastAPI chat endpoint"]
    API --> Auth["Authenticate bearer key and validate request"]
    Auth -.->|Read key and client| DB[("PostgreSQL")]
    Auth -->|Accepted| Limit["Debit per-client token bucket"]
    Limit -.->|Atomic update| Redis[("Redis")]
    Limit -->|Admitted| Route["Select next deployment within route deadline"]
    Route --> Reserve["Reserve estimated attempt cost"]
    Reserve -.->|Commit reservation| DB
    Reserve -->|Reserved| Adapter["LiteLLM adapter and one-POST guard"]
    Adapter --> Pool["Shared HTTPX transport"]
    Pool --> Upstream["Selected Groq or Gemini mock"]
    Upstream --> Result["Validate response and classify outcome"]
    Result --> Settle["Settle usage or retain unresolved hold"]
    Settle -.->|Commit attempt outcome| DB
    Settle -->|429 or 503 with another attempt available| Route
    Settle -->|Success or terminal error| Reply["Return completion or sanitized error"]
    API -.->|Request and attempt telemetry| Telemetry["Structured logs, OpenTelemetry, and /metrics"]
    Prom["Prometheus"] -->|Scrape /metrics| Telemetry
    Grafana["Grafana"] -->|Query metrics| Prom
```

Rejected requests can exit during authentication, validation, rate limiting, or budget admission before any upstream dispatch. Redis charges one request unit for the whole chat, while PostgreSQL records each reserved attempt, including fallbacks. A successful response reports usage for the returned completion.

## Technology stack

Python 3.12, FastAPI, Uvicorn, LiteLLM, HTTPX, PostgreSQL with async SQLAlchemy and Alembic, Redis, Docker Compose, OpenTelemetry, Prometheus, Grafana, pytest, and Locust.

## Quick start

Use PowerShell 7 with Python 3.12, uv, and Docker Compose. Run these commands from the repository root on a fresh setup.

```powershell
Copy-Item .env.example .env
uv sync --locked
```

Set a local `POSTGRES_PASSWORD` in `.env` and put the same password in `LLM_GATEWAY_DATABASE_URL` (URL-encoded if needed). Set `GRAFANA_ADMIN_PASSWORD` as well because Compose resolves variables for the whole file.

```powershell
docker compose up -d postgres redis
docker compose exec -T postgres pg_isready -h 127.0.0.1 -U gateway -d gateway
```

Once PostgreSQL accepts connections, apply the schema and issue a demo key.

```powershell
uv run --locked alembic upgrade head
$client = uv run --locked python -m llm_gateway.admin create-client 'Local demo' | ConvertFrom-Json
$key = (uv run --locked python -m llm_gateway.admin issue-key $client.client_id | ConvertFrom-Json).api_key
```

Run the mock upstream and gateway in two separate PowerShell windows.

```powershell
# Mock upstream
uv run --locked python tests/mock_upstream.py --port 9000

# Gateway
uv run --locked uvicorn llm_gateway.main:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

Back in the first window, send a chat request using the issued key.

```powershell
$body = @{
    model = 'gateway-default'
    messages = @(@{ role = 'user'; content = 'Hello, gateway' })
} | ConvertTo-Json -Depth 5

Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post `
    -Headers @{ Authorization = "Bearer $key" } -ContentType 'application/json' -Body $body
```

The default mock returns a text completion and fixture token usage. `GET /health` reports liveness. Use `uv run --locked python -m llm_gateway.admin --help` for client management, limits, budgets, and usage queries.

The default uses one mock deployment. Set `LLM_GATEWAY_DEPLOYMENTS` to an ordered JSON array of deployments with `name`, `model`, and `base_url` to configure fallback.

## Observability

The gateway emits JSON request and attempt logs without prompts, completions, or credentials. Set `LLM_GATEWAY_TRACE_EXPORTER=console` before starting the gateway to see OpenTelemetry spans for authentication, Redis admission, routing, and accounting.

`GET /metrics` exposes request and upstream latency, errors, fallback counts, admission rejects, and persisted usage and cost. On Docker Desktop, `docker compose up -d prometheus grafana` starts the local scrape and dashboard services. Open Grafana at `http://127.0.0.1:3000` and sign in as `admin` with the password from your `.env`. [Dashboard definition](monitoring/grafana/dashboards/gateway.json)

## Benchmarks and validation

Two matched Locust runs on Windows used one native Uvicorn worker, Docker PostgreSQL and Redis, and a zero-delay Groq-compatible HTTP mock. Each run used one finite-budget client per concurrency level, four seconds of warm-up, and eight seconds of measurement. Latencies describe successful requests. TCP counts cover chat POSTs observed by the mock, including warm-up and drain.

| Concurrent users | Successes/s before → pooled | Mean / p50 / p95 before (ms) | Mean / p50 / p95 pooled (ms) | TCP connections / POSTs before → pooled |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 10.50 → 13.38 | 94.1 / 89.2 / 128.5 | 75.1 / 74.5 / 89.8 | 110/110 → 1/144 |
| 10 | 21.38 → 21.88 | 472.3 / 477.6 / 567.6 | 453.0 / 458.9 / 500.0 | 263/263 → 2/275 |
| 50 | 20.62 → 21.38 | 2,443.6 / 2,366.0 / 3,193.0 | 2,270.0 / 2,291.6 / 3,081.5 | 271/271 → 2/283 |
| 100 | 22.00 → 20.88 | 5,220.1 / 5,266.3 / 6,403.6 | 4,425.2 / 4,598.0 / 6,036.6 | 299/299 → 2/323 |

Both sweeps had zero unexpected errors. In the pooled sweep, at least 1,018 of 1,025 upstream POSTs reused connections already observed in their case. Throughput stayed around 21 successes/s from 10 to 100 pooled users, while tail latency rose under same-client contention.

Separate 50 ms mock cases verified scheduled fallback. Admission cases verified expected rate and budget rejections, including zero upstream calls in the zero-budget case. The harness reconciled mock handoffs, PostgreSQL token and cost totals, and Prometheus metrics. [Benchmark harness](benchmarks/run.py)

The full regression passed **104 tests** with Docker PostgreSQL, Redis, and local mocks. Coverage includes concurrent request isolation, TCP reuse for both provider adapters, timeout and disconnect handling, duplicate dispatch prevention, and socket closure at shutdown.

## Limitations

- Chat supports one configured alias and non-streaming text. Tool calls and multimodal inputs are outside the API contract.
- Upstream URLs are restricted to loopback HTTP mocks. The results measure local TCP reuse. Live-provider latency, TLS savings, and billing behavior remain unverified.
- Monthly budgets use estimated reservations and configured token prices. Reported cost can exceed its reservation, and ambiguous attempts can require manual reconciliation. The benchmark uses one worker and a single client per case.

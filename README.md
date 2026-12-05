# LLM Gateway

A portfolio backend for unified access to LLM providers. It serves plain-text, non-streaming OpenAI-compatible chat through a configured pool of local Groq and Gemini mocks.

## Run locally

Use PowerShell 7 from the project directory with Python 3.12 and uv installed. The setup was verified with uv 0.11.6. If Python 3.12 is missing, use `uv python install 3.12`. Copy `.env.example` to `.env` on a fresh setup and run `uv sync --locked`.

- For native PostgreSQL and Redis, set `LLM_GATEWAY_DATABASE_URL` and `LLM_GATEWAY_REDIS_URL` in `.env`. Use a PostgreSQL database dedicated to the gateway.
- For Docker Compose, keep the database password in the URL in sync with `POSTGRES_PASSWORD` and set `GRAFANA_ADMIN_PASSWORD` in `.env`. Run `docker compose up -d postgres redis` to start only the gateway's database and rate limiter. Compose publishes PostgreSQL on `127.0.0.1:55432` and Redis on `127.0.0.1:56379`. If you copied an older `.env.example`, update the host ports in both gateway URLs.

Once both services accept connections, migrate the gateway database and issue a demo key.

```powershell
uv run --locked alembic upgrade head
$client = uv run --locked python -m llm_gateway.admin create-client 'Local demo' | ConvertFrom-Json
$issued = uv run --locked python -m llm_gateway.admin issue-key $client.client_id | ConvertFrom-Json
$env:LLM_GATEWAY_API_KEY = $issued.api_key
```

Start the local mock in another PowerShell window.

```powershell
uv run --locked python tests/mock_upstream.py --port 9000
```

In a third window, start the gateway.

```powershell
uv run --locked uvicorn llm_gateway.main:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

Return to the first window to send a chat request or check liveness.

```powershell
$body = @{
    model = 'gateway-default'
    messages = @(@{ role = 'user'; content = 'Hello, gateway' })
    max_tokens = 64
} | ConvertTo-Json -Depth 5
$chat = Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body `
    -Headers @{ Authorization = "Bearer $env:LLM_GATEWAY_API_KEY" } -ResponseHeadersVariable chatHeaders
$requestId = [string] ($chatHeaders['X-Request-ID'] | Select-Object -First 1)
$chat
curl.exe http://127.0.0.1:8000/health
```

The health check returns `{"status":"ok"}`. The mock completion returns `Hello from the local mock.` and fixture usage. To try fallback, stop the gateway, set this variable in its PowerShell window, and run the same gateway command again. The existing mock server serves both deployments.

```powershell
$env:LLM_GATEWAY_DEPLOYMENTS = '[{"name":"groq-primary","model":"groq/gateway-mock","base_url":"http://127.0.0.1:9000/unavailable/v1"},{"name":"gemini-backup","model":"gemini/gemini-2.5-flash","base_url":"http://127.0.0.1:9000/success/v1"}]'
```

The same HTTP request now succeeds through Gemini after the Groq mock returns 503. Replacing `unavailable` with `throttle` exercises a 429 fallback. Use `Remove-Item Env:LLM_GATEWAY_DEPLOYMENTS` and restart to restore the default single-mock demo.

The OpenAI Python SDK works with the local API base and the issued gateway key.

```python
import os

from openai import OpenAI

with OpenAI(
    base_url="http://127.0.0.1:8000/v1", api_key=os.environ["LLM_GATEWAY_API_KEY"], max_retries=0
) as client:
    result = client.chat.completions.create(
        model="gateway-default",
        messages=[{"role": "user", "content": "Hello, gateway"}],
    )
    print(result.choices[0].message.content)
```

## Chat contract

`POST /v1/chat/completions` accepts the configured `model` alias and 1–64 messages. Each message has a `system`, `user`, or `assistant` role and plain-text `content` of 1–8192 characters. The optional `max_tokens` is an integer from 1–4096 and defaults to 256. Optional `temperature` is a number from 0–2. `stream` can be omitted or set to `false`. Other fields and non-text content receive a 400.

A success contains one assistant choice, the alias in `model`, and `usage` from the successful attempt. Groq-style responses without usage return `null`. Gemini responses missing required usage metadata receive a 502. An ordinary provider output limit returns `finish_reason: "length"`. A response that requests provider continuation receives a 502. Chat responses and upstream attempts share an `X-Request-ID`. Each upstream POST also carries `X-Attempt-ID` in the form `<request-id>-<ordinal>`, starting at 1.

| HTTP status | Meaning |
|---|---|
| 400 | Invalid or unsupported request |
| 401 | Missing, invalid or revoked API key, or disabled client |
| 404 | Unknown model alias |
| 429 | Client rate limit (`client_rate_limited`, with `Retry-After` in seconds), monthly budget (`budget_exhausted`), or upstream rate limit |
| 502 | Unusable upstream response or other upstream failure |
| 503 | Authentication, Redis, usage accounting or upstream unavailable, or a finite budget cannot price the next attempt (`budget_unpriceable`) |
| 504 | Upstream attempt timed out |
| 500 | Unexpected gateway error |

Errors use `{"error":{"message":"…","type":"…","param":null,"code":"…"}}`. Only a raw upstream 429 or 503 triggers fallback. Other upstream errors, timeouts, malformed completions and client disconnects stop the route. If all allowed attempts fail, the gateway returns the last attempt's sanitized error, or a 504 if the overall timeout expires.

## Configuration and tests

Copy `.env.example` to `.env` to customize the demo. Process variables override `.env`. The gateway serves one alias. Set `LLM_GATEWAY_DEPLOYMENTS` to a nonempty JSON array to give that alias an ordered pool of deployments. Each entry has a unique `name`, a `groq/...` or `gemini/...` model, and an HTTP `base_url` on `127.0.0.1`. The pool should contain deployments compatible with the documented chat contract. Without a pool, the gateway uses `LLM_GATEWAY_UPSTREAM_MODEL` and `LLM_GATEWAY_UPSTREAM_BASE_URL` as a single deployment.

| Setting | Default |
|---|---:|
| `LLM_GATEWAY_MAX_ATTEMPTS` | 2 |
| `LLM_GATEWAY_UPSTREAM_TIMEOUT_SECONDS` | 10 |
| `LLM_GATEWAY_TOTAL_TIMEOUT_SECONDS` | 20 |
| `LLM_GATEWAY_REDIS_URL` | `redis://127.0.0.1:6379/0` |
| `LLM_GATEWAY_PRICING` | `{}` |
| `LLM_GATEWAY_TRACE_EXPORTER` | `off` |

The attempts run in pool order. Each has one HTTP dispatch available and can use only the time left under the overall timeout. PostgreSQL records the usage and cost status of each reserved attempt. The public response's `usage` continues to describe only the returned completion.

Each gateway worker creates a verified SSL context and an HTTPX connection pool at startup and closes the pool at shutdown. LiteLLM uses an attempt-local handler that can reuse a connection to the same upstream origin. The pool allows 100 connections, keeps up to 20 idle connections, and expires idle connections after five seconds. The loopback mocks exercise TCP reuse. See the [pooling benchmark](docs/BENCHMARK.md#upstream-http-connection-pooling) for the measured results.

A failed gateway response can accompany a committed provider charge if the upstream completed and settlement finished after its deadline. The SDK example above disables automatic retries because a retry starts a new gateway request and can incur another charge.

```powershell
uv run --locked pytest -q
```

The tests start their own mock and gateway servers on ephemeral loopback ports. LiteLLM can fetch public tiktoken vocabulary files on first use. Set `CUSTOM_TIKTOKEN_CACHE_DIR` to a writable, prepopulated cache for offline verification. The infrastructure tests write synthetic data. Start disposable PostgreSQL and Redis instances before running the commands below, and replace the example URLs with those instances' connection details.

```powershell
$env:LLM_GATEWAY_DATABASE_URL = 'postgresql+asyncpg://gateway@127.0.0.1:55432/gateway_test'
$env:LLM_GATEWAY_TEST_DATABASE_URL = $env:LLM_GATEWAY_DATABASE_URL
$env:LLM_GATEWAY_TEST_REDIS_URL = 'redis://127.0.0.1:56379/0'
uv run --locked alembic upgrade head
uv run --locked pytest -q
```

## Client administration

The local CLI prints JSON. Issuance displays the plaintext key once and returns the key ID used for revocation. PostgreSQL stores a hash of the key. A client defaults to 60 requests per minute and a burst of 10. Use `--rpm` and `--burst` on `create-client` or update both on an existing client.

```powershell
uv run --locked python -m llm_gateway.admin list-clients
uv run --locked python -m llm_gateway.admin set-rate-limit $client.client_id --rpm 30 --burst 5
uv run --locked python -m llm_gateway.admin revoke-key $issued.key_id
uv run --locked python -m llm_gateway.admin disable-client $client.client_id
```

The rate limiter shares one bucket across a client's keys. A chat that passes Redis consumes one request unit, even if a budget check blocks it or fallback sends multiple attempts. Redis outages return 503 before provider dispatch. A Redis restart clears the temporary buckets. `GET /health` remains public and reports gateway liveness.

### Monthly budget and usage

Clients start with an unlimited monthly budget. Set a USD limit at creation or update it later. Prices use integer microdollars per million input and output tokens, keyed by the configured upstream model. The examples use synthetic mock prices. Set the pricing variable in the gateway process before starting it.

```powershell
$env:LLM_GATEWAY_PRICING = '{"groq/gateway-mock":{"input_microusd_per_million":100000,"output_microusd_per_million":200000},"gemini/gemini-2.5-flash":{"input_microusd_per_million":150000,"output_microusd_per_million":250000}}'
uv run --locked python -m llm_gateway.admin set-budget $client.client_id --monthly-usd 0.001
# Send a chat with the issued key and the priced gateway running, then inspect usage.
uv run --locked python -m llm_gateway.admin usage $client.client_id
uv run --locked python -m llm_gateway.admin usage $client.client_id --request-id $requestId
uv run --locked python -m llm_gateway.admin set-budget $client.client_id --monthly-usd 0
# Send another chat to see a 429 budget_exhausted, then restore unlimited admission.
uv run --locked python -m llm_gateway.admin set-budget $client.client_id --monthly-usd unlimited
```

Set `$requestId` from the chat response's `X-Request-ID` header. Use `usage --month YYYY-MM` for another UTC period. Monetary results are integer picoUSD, where `1 USD = 1,000,000,000,000 picoUSD`. Monthly token sums cover reported usage. Individual attempts show absent usage and cost as `null`.

Before each attempt the gateway reserves its estimated cost against the client's UTC monthly limit. Keys for the same client share that limit. The estimate allows for the request's UTF-8 text, message framing, output cap and the stock mocks' fixture minimums. Recorded usage replaces the estimate when the input and output counts explain the reported total and a price is available. Missing usage, ambiguous failures and interrupted settlement retain exposure. Include `"unbilled_statuses":[429,503]` on a deployment only when those statuses are confirmed pre-generation rejections on that mock. Reported usage takes precedence. Current-month attempts without a bounded hold block finite-budget dispatch until reconciled. The local `reconcile-attempt CLIENT ATTEMPT --cost-usd X --reason TEXT` command records a verified cost and an audit note. Budget amounts and estimates cover the configured local mock pricing model. Any usage-derived cost above the estimate is recorded in full and can block later dispatch.

## Observability

Run the gateway with the README's loopback bind and `--no-access-log`. It emits structured JSON request and attempt events through the Uvicorn logger. Match `request_id` and `attempt_id` to the `X-Request-ID` response header and the headers sent to the local mock.

Use `LLM_GATEWAY_TRACE_EXPORTER=console` in the gateway window to export OpenTelemetry spans to stdout. Restart the gateway after changing this setting. `off` disables trace export. Both modes retain Prometheus metrics and structured logs.

```powershell
$env:LLM_GATEWAY_TRACE_EXPORTER = 'console'
uv run --locked uvicorn llm_gateway.main:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
# In a second window, run the chat example above, then scrape the gateway.
curl.exe -fsS http://127.0.0.1:8000/metrics
```

`GET /metrics` is unauthenticated for scraping. Keep it on a loopback or private network and block it at any public reverse proxy. Scrapes do not increment gateway request metrics. Metrics reset on restart. Use the admin CLI for durable per-client accounting.

| Metric | Labels and measurement |
|---|---|
| `llm_gateway_requests_total` | Route and status of completed HTTP exchanges |
| `llm_gateway_request_errors_total` | Route and normalized error code |
| `llm_gateway_request_duration_seconds` | Request latency histogram by route |
| `llm_gateway_requests_in_flight` | Current request gauge by route |
| `llm_gateway_upstream_attempts_total` | Transport handoffs by provider and outcome |
| `llm_gateway_upstream_duration_seconds` | Upstream attempt latency histogram by provider |
| `llm_gateway_fallbacks_total` | Dispatched fallback attempts by the previous rejection reason |
| `llm_gateway_rate_limit_rejections_total` | Redis request-limit rejects |
| `llm_gateway_budget_rejections_total` | Budget rejects by `exhausted` or `unpriceable` |
| `llm_gateway_tokens_total` | Reported and persisted tokens by `input`, `output`, and `total` |
| `llm_gateway_recorded_cost_usd_total` | Persisted usage-derived USD cost projected into a Prometheus counter |

Traces group authentication, rate limiting, and routing under the gateway HTTP span. The routing span contains budget reservation, provider attempt, and usage settlement spans, plus a fallback event when a backup dispatches. A valid incoming W3C `traceparent` can link these spans to a caller. Trace export runs in the background with a bounded buffer. Telemetry omits credentials, content, arbitrary request paths and user-supplied model names. Request and attempt IDs appear in logs and spans only.

### Prometheus and Grafana

Use Docker Desktop in Linux-container mode. Set a unique `GRAFANA_ADMIN_PASSWORD` in your gitignored `.env`. If it does not have a password yet, PowerShell can generate one without printing it.

```powershell
$grafanaPassword = [Convert]::ToHexString([Security.Cryptography.RandomNumberGenerator]::GetBytes(24))
Add-Content -LiteralPath .env -Value "GRAFANA_ADMIN_PASSWORD=$grafanaPassword"
Remove-Variable grafanaPassword
```

From the project directory, with `.env` configured, check and start all four services.

```powershell
docker compose config --quiet
docker compose up -d
docker compose ps
```

Start the mock and gateway natively using the earlier `uv` commands. Keep Uvicorn bound to `127.0.0.1:8000`. On Docker Desktop for Windows, Prometheus reaches that listener through `host.docker.internal` and scrapes `/metrics` every 15 seconds. Check that the `llm-gateway` job reports `UP`. [Prometheus targets](http://127.0.0.1:9090/targets)

Sign in as `admin` using `GRAFANA_ADMIN_PASSWORD` from your local `.env`. Grafana uses this value when it initializes its volume. For an existing volume, change the password in Grafana. Both monitoring UIs publish on IPv4 loopback. [LLM Gateway dashboard](http://127.0.0.1:3000/d/llm-gateway/llm-gateway)

Grafana provisions the data source and dashboard at startup from `monitoring/grafana/provisioning/`. Edit `monitoring/grafana/dashboards/gateway.json` to update the dashboard. Grafana polls the dashboard directory every 15 seconds.

Send a few demo requests, wait for Prometheus to scrape them, then send more so rate queries have samples before and after the change. Try the fallback and budget examples above. To exercise Redis rejection, create a separate client with `--rpm 1 --burst 1` and send two requests in quick succession using its key. Choose a dashboard time range that includes the traffic. Latency percentiles estimate from histogram buckets, and short-lived in-flight requests can finish between scrapes. Some series appear after their first event. Token and USD panels show cumulative process counters for reported and committed usage. PostgreSQL and the admin CLI retain the durable, per-client details.

```powershell
# Stop monitoring only, or stop the entire Compose stack.
docker compose stop prometheus grafana
docker compose stop
```

Stopping preserves the PostgreSQL, Prometheus and Grafana volumes. Redis buckets are temporary and reset when Redis restarts. Stop the native mock and gateway with Ctrl+C in their terminals. See the [Phase 1.7 validation commands and results](docs/STATUS.md#phase-17-implementation-and-validation).

## Run the benchmarks

The Phase 1.8 harness runs Locust, a dedicated native gateway on port 8001, and a local upstream mock on port 9001. It uses the Compose PostgreSQL and Redis services with an isolated database and Redis DB 2.

```powershell
docker compose up -d
# Create the benchmark database once.
docker compose exec -T postgres createdb -U gateway gateway_benchmark
uv run --locked --group bench python -m benchmarks.run --monitor --fault-users 2 --output tmp/benchmark.json
```

The runner migrates the benchmark database, creates and disables synthetic clients, and saves aggregate data without credentials. With `--monitor`, it temporarily points Prometheus at the benchmark gateway and restores its normal scrape configuration at exit. The [benchmark report](docs/BENCHMARK.md) describes the scenarios, measurements, and local environment.

## Project docs


- [Status](docs/STATUS.md) records checks and open risks.
- [Plan](docs/PLAN.md) defines the roadmap and acceptance gates.
- [Architecture](docs/ARCHITECTURE.md) describes the app and intended Part 1 design.
- [Decisions](docs/DECISIONS.md) records choices and SDK findings.
- [Learning guide](docs/LEARNING.md) follows the code in request order.
- [Research archive](docs/RESEARCH.md) is a future Part 2 reference.

# LLM Gateway

A portfolio backend for unified access to LLM providers. Phase 1.2 serves plain-text, non-streaming OpenAI-compatible chat through a configured pool of local Groq and Gemini mocks.

## Run locally

Use PowerShell from the project directory with Python 3.12 and uv installed. The setup was verified with uv 0.11.6. If Python 3.12 is missing, use `uv python install 3.12`.

```powershell
uv sync --locked
uv run --locked python tests/mock_upstream.py --port 9000
```

In a second window, start the gateway.

```powershell
uv run --locked uvicorn llm_gateway.main:create_app --factory --host 127.0.0.1 --port 8000 --no-access-log
```

In a third window, send a chat request or check liveness.

```powershell
$body = @{
    model = 'gateway-default'
    messages = @(@{ role = 'user'; content = 'Hello, gateway' })
    max_tokens = 64
} | ConvertTo-Json -Depth 5
Invoke-RestMethod http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType 'application/json' -Body $body
curl.exe http://127.0.0.1:8000/health
```

The health check returns `{"status":"ok"}`. The mock completion returns `Hello from the local mock.` and fixture usage. To try fallback, stop the gateway, set this variable in its PowerShell window, and run the same gateway command again. The existing mock server serves both deployments.

```powershell
$env:LLM_GATEWAY_DEPLOYMENTS = '[{"name":"groq-primary","model":"groq/gateway-mock","base_url":"http://127.0.0.1:9000/unavailable/v1"},{"name":"gemini-backup","model":"gemini/gemini-2.5-flash","base_url":"http://127.0.0.1:9000/success/v1"}]'
```

The same HTTP request now succeeds through Gemini after the Groq mock returns 503. Replacing `unavailable` with `throttle` exercises a 429 fallback. Use `Remove-Item Env:LLM_GATEWAY_DEPLOYMENTS` and restart to restore the default single-mock demo.

The OpenAI Python SDK works with the local API base and a dummy key.

```python
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local-test", max_retries=0) as client:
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
| 404 | Unknown model alias |
| 429 | Upstream rate limit |
| 502 | Unusable upstream response or other upstream failure |
| 503 | Upstream unavailable |
| 504 | Upstream attempt timed out |

Errors use `{"error":{"message":"…","type":"…","param":null,"code":"…"}}`. Only a raw upstream 429 or 503 triggers fallback. Other upstream errors, timeouts, malformed completions and client disconnects stop the route. If all allowed attempts fail, the gateway returns the last attempt's sanitized error, or a 504 if the overall timeout expires.

## Configuration and tests

Copy `.env.example` to `.env` to customize the demo. Process variables override `.env`. The gateway serves one alias. Set `LLM_GATEWAY_DEPLOYMENTS` to a nonempty JSON array to give that alias an ordered pool of deployments. Each entry has a unique `name`, a `groq/...` or `gemini/...` model, and an HTTP `base_url` on `127.0.0.1`. The pool should contain deployments compatible with the documented chat contract. Without a pool, the gateway uses `LLM_GATEWAY_UPSTREAM_MODEL` and `LLM_GATEWAY_UPSTREAM_BASE_URL` as a single deployment.

| Setting | Default |
|---|---:|
| `LLM_GATEWAY_MAX_ATTEMPTS` | 2 |
| `LLM_GATEWAY_UPSTREAM_TIMEOUT_SECONDS` | 10 |
| `LLM_GATEWAY_TOTAL_TIMEOUT_SECONDS` | 20 |

The attempts run in pool order. Each has one HTTP dispatch available and can use only the time left under the overall timeout. The gateway retains request-local attempt records for future accounting. Live provider endpoints and durable usage storage are outside the current implementation.

```powershell
uv run --locked pytest -q
```

The tests start their own mock and gateway servers on ephemeral loopback ports. LiteLLM can fetch public tiktoken vocabulary files on first use. Set `CUSTOM_TIKTOKEN_CACHE_DIR` to a writable, prepopulated cache for offline verification.

## PostgreSQL foundation

Phase 1.3A adds the database schema for future client authentication. The mock chat demo can still run without PostgreSQL. Migrations were validated on native PostgreSQL 17.12. Compose startup remains pending. Copy `.env.example` to `.env` for a new setup, or add its two PostgreSQL settings to your existing `.env`.

```powershell
docker compose up -d postgres
uv run --locked alembic upgrade head
```

Run the migration once PostgreSQL is ready to accept connections. Keep the local Compose password and database URL in sync.

## Project docs

- [Status](docs/STATUS.md) records checks and open risks.
- [Plan](docs/PLAN.md) defines the roadmap and acceptance gates.
- [Architecture](docs/ARCHITECTURE.md) describes the app and intended Part 1 design.
- [Decisions](docs/DECISIONS.md) records choices and SDK findings.
- [Learning guide](docs/LEARNING.md) follows the code in request order.
- [Research archive](docs/RESEARCH.md) is a future Part 2 reference.

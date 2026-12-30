# LLM Gateway

LLM Gateway lets applications use one OpenAI-compatible chat endpoint across multiple providers. Each application sends a gateway API key and a model alias. Operators can change the provider order, rate limits and monthly budgets without changing application code.

The `POST /v1/chat/completions` endpoint supports non-streaming text chat, function calls, tool results and structured outputs. Model capabilities vary by provider.

## Architecture

1. FastAPI authenticates the client key. A Redis token bucket enforces the client's rate and burst limits once per request, even when the gateway tries multiple providers.
2. The gateway resolves the alias to an ordered list of deployments. Before each provider call, PostgreSQL records the attempt and reserves its estimated maximum cost against the client's UTC monthly budget.
3. LiteLLM sends the request. Only an explicit upstream HTTP 429 or 503 can trigger fallback, subject to the attempt limit and route deadline. Reported token usage settles the charge at configured rates. A timeout after dispatch can leave a hold for manual reconciliation.
4. Prometheus scrapes `/metrics`. Grafana displays traffic, latency, provider failures, fallback, rejections, tokens, costs and holds.

The budget check includes recorded costs, outstanding holds and the next reservation. The ledger uses configured token prices, so the monthly limit controls admission and actual provider invoices can differ.

## Run locally

The default configuration uses local mocks and requires no provider credentials. With Docker Compose installed, copy the example configuration.

```sh
cp .env.example .env
```

Replace the PostgreSQL and Grafana passwords in `.env`. Use the same PostgreSQL password in `POSTGRES_PASSWORD` and `LLM_GATEWAY_DATABASE_URL`. For URL-reserved characters, use the percent-encoded password in the URL and set `POSTGRES_PASSWORD_URL_ENCODED` to that encoded value.

```sh
docker compose up -d --build --wait
curl http://127.0.0.1:8000/health
docker compose exec gateway python -m llm_gateway.admin create-client demo --monthly-usd 2
docker compose exec gateway python -m llm_gateway.admin issue-key 1
```

The gateway applies migrations at startup. Replace `1` with the `client_id` from `create-client`. Copy the `api_key` from `issue-key` into the `GATEWAY_API_KEY` environment variable. The gateway stores only the key hash.

## Python SDK

Install the SDK with `python -m pip install openai==3.63.0` and run this example.

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://127.0.0.1:8000/v1",
    api_key=os.environ["GATEWAY_API_KEY"],
    max_retries=0,
)

response = client.chat.completions.with_raw_response.create(
    model="general",
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=128,
)
reply = response.parse()
print(reply.choices[0].message.content)
print(reply.usage)
print(response.headers["X-Request-ID"])
```

The `general` alias sends the request to a Groq-style mock that returns HTTP 503. The gateway releases that reservation and tries a Gemini-style mock, which returns `Hello from the local mock.` with five input tokens and two output tokens.

To inspect both attempts, set `REQUEST_ID` to the printed request ID and replace `1` with your client ID.

```sh
docker compose exec gateway python -m llm_gateway.admin usage 1 --request-id "$REQUEST_ID"
```

## Hosted providers

Use the commented hosted example in [.env.example](.env.example) for Groq, Gemini, OpenAI, Anthropic or Mistral.

1. Replace the mock `LLM_GATEWAY_DEPLOYMENTS` and `LLM_GATEWAY_MODEL_ALIASES`. Set each deployment's model, official API base, input ceiling and `api_key_env`. Keep a `general` alias for the SDK example.
2. Set the referenced provider keys privately in `.env`. Replace `LLM_GATEWAY_PRICING` with verified input and output rates in microdollars per million tokens for each hosted model.
3. Set `LLM_GATEWAY_HOSTED_ENABLED=true` and run `docker compose up -d --force-recreate --wait gateway`.

## Administration

The dashboard is disabled by default. Set `LLM_GATEWAY_ADMIN_TOKEN` to a random secret of at least 16 printable ASCII characters without spaces. For Compose, set `LLM_GATEWAY_ADMIN_ALLOW_REMOTE=true` to accept Docker bridge traffic and keep the host binding on `127.0.0.1`. Run `docker compose up -d --force-recreate --wait gateway` and sign in at [Admin](http://127.0.0.1:8000/admin).

Create clients, issue or revoke keys, adjust budgets and review monthly usage. Admin sessions run in memory with one worker. Use the CLI for rate limits, disabling clients and reconciling holds.

```sh
docker compose exec gateway python -m llm_gateway.admin usage 1
```

Open [Grafana](http://127.0.0.1:3000/d/llm-gateway/llm-gateway) or [Prometheus](http://127.0.0.1:9090).

## Running tests

Install the locked dependencies with `uv sync --locked` using Python 3.12. Integration tests require a disposable PostgreSQL database and Redis instance. Tests that require an unset service URL are skipped.

For a full run, export `LLM_GATEWAY_TEST_DATABASE_URL` (a `postgresql+asyncpg://` URL) and `LLM_GATEWAY_TEST_REDIS_URL` (a `redis://` URL). Apply the migrations to the test database from the repository root.

```sh
LLM_GATEWAY_DATABASE_URL="$LLM_GATEWAY_TEST_DATABASE_URL" .venv/bin/alembic upgrade head
```

Run pytest from a directory without a deployment `.env` so its model aliases cannot override fixture settings.

```sh
mkdir -p .pytest_cache
cd .pytest_cache
LITELLM_OFFLINE_MODE=true LITELLM_LOCAL_MODEL_COST_MAP=true ../.venv/bin/python -m pytest -q ../tests
```

On Windows, use the executables in `.venv\Scripts` and set environment variables with `$env:NAME` in PowerShell.

## Provider verification

Local tests cover fallback, rate limits and budget rejection. Hosted checks with Groq and Gemini covered multi-turn chat, function calls and structured JSON. Groq returned a final answer after receiving the tool result. Gemini requested another tool call in the same scenario. Two earlier Gemini requests timed out and retained budget holds.

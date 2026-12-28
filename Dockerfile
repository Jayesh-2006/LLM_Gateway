FROM ghcr.io/astral-sh/uv:0.11.6 AS uv
FROM python:3.12-slim

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV PATH="/app/.venv/bin:${PATH}" \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache
COPY src/ src/
RUN uv sync --locked --no-dev --no-editable --no-cache
COPY alembic.ini ./
COPY migrations/ migrations/
COPY tests/mock_upstream.py tests/mock_upstream.py

CMD ["sh", "-c", "alembic upgrade head && exec uvicorn llm_gateway.main:create_app --factory --host 0.0.0.0 --port 8000 --workers 1 --timeout-graceful-shutdown 30 --no-access-log"]

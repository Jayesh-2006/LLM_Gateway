import os

import pytest

from llm_gateway.security.rate_limit import TokenBucket


@pytest.fixture
def postgres_settings(monkeypatch):
    url = os.environ.get("LLM_GATEWAY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set LLM_GATEWAY_TEST_DATABASE_URL to a disposable migrated PostgreSQL database")
    monkeypatch.setenv("LLM_GATEWAY_DATABASE_URL", url)
    return url


@pytest.fixture
def allow_rate_limit(monkeypatch):
    async def admit(self, client_id, rpm, burst):
        return None

    monkeypatch.setattr(TokenBucket, "acquire", admit)

import os

import pytest

@pytest.fixture
def postgres_settings(monkeypatch):
    url = os.environ.get("LLM_GATEWAY_TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set LLM_GATEWAY_TEST_DATABASE_URL to a disposable migrated PostgreSQL database")
    monkeypatch.setenv("LLM_GATEWAY_DATABASE_URL", url)
    return url


@pytest.fixture
def redis_url(monkeypatch):
    url = os.environ.get("LLM_GATEWAY_TEST_REDIS_URL")
    if not url:
        pytest.skip("Set LLM_GATEWAY_TEST_REDIS_URL to a disposable Redis instance")
    monkeypatch.setenv("LLM_GATEWAY_REDIS_URL", url)
    return url

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from llm_gateway.config import Settings
from llm_gateway.main import create_app


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LLM_GATEWAY_APP_NAME", raising=False)


def test_health():
    app = create_app()
    with TestClient(app) as client:
        response = client.get("/health")

    assert app.title == "LLM Gateway"
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_unexpected_request_error_uses_the_safe_error_contract(caplog):
    app = create_app()

    @app.get("/unexpected")
    async def unexpected():
        raise RuntimeError("synthetic-private-error")

    with TestClient(app) as client:
        response = client.get("/unexpected")

    assert response.status_code == 500
    assert response.headers["X-Request-ID"]
    assert response.json()["error"]["code"] == "internal_error"
    assert "synthetic-private-error" not in response.text + caplog.text


def test_dotenv_and_environment_precedence(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        'LLM_GATEWAY_APP_NAME="Local Gateway"\nUNRELATED_SETTING=ignored\n',
        encoding="utf-8",
    )

    assert create_app().title == "Local Gateway"

    monkeypatch.setenv("LLM_GATEWAY_APP_NAME", "Environment Gateway")
    assert create_app().title == "Environment Gateway"


def test_blank_app_name_fails_validation(monkeypatch):
    monkeypatch.setenv("LLM_GATEWAY_APP_NAME", "   ")

    with pytest.raises(ValidationError) as error:
        create_app()

    assert error.value.errors()[0]["loc"] == ("app_name",)


@pytest.mark.parametrize("url", [
    "http://:fake-secret@127.0.0.1:6379/0",
    "redis://:fake-secret@127.0.0.1:99999/0",
    "redis://:fake-secret@127.0.0.1:6379/not-a-db",
    "redis://:fake-secret@127.0.0.1:6379/0?socket_timeout=120",
])
def test_redis_url_rejects_bad_configuration_without_exposing_credentials(url):
    with pytest.raises(ValidationError, match="Redis URL|redis://") as error:
        Settings(redis_url=url, _env_file=None)
    assert "fake-secret" not in str(error.value)

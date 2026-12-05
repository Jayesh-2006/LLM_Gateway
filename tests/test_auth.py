import asyncio
import json
import socket
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from openai import OpenAI

from llm_gateway.admin import main
from llm_gateway.security.auth import generate_api_key, hash_api_key
from llm_gateway.config import Settings
from llm_gateway.storage.database import create_database_engine, create_session_factory
from llm_gateway.main import create_app
from llm_gateway.storage.models import ApiKey
from mock_upstream import mock_upstream
from test_chat_http import CHAT, serve_gateway


CHAT_PATH = "/v1/chat/completions"


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


def admin_command(capsys, *args):
    assert main([str(arg) for arg in args]) == 0
    output = capsys.readouterr()
    assert output.err == ""
    return json.loads(output.out)


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Basic invalid"}])
def test_missing_or_malformed_credentials_never_dispatch(monkeypatch, headers):
    with mock_upstream() as upstream:
        monkeypatch.setenv("LLM_GATEWAY_UPSTREAM_BASE_URL", upstream.base_url("success"))
        with TestClient(create_app()) as client:
            response = client.post(CHAT_PATH, json=CHAT, headers=headers)
            assert client.get("/health").status_code == 200
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.headers["x-request-id"]
        assert response.json()["error"]["code"] == "invalid_api_key"
        assert upstream.count() == 0


def test_database_connection_failure_fails_closed(monkeypatch, caplog):
    with socket.socket() as unavailable, mock_upstream() as upstream:
        unavailable.bind(("127.0.0.1", 0))
        port = unavailable.getsockname()[1]
        monkeypatch.setenv(
            "LLM_GATEWAY_DATABASE_URL",
            f"postgresql+asyncpg://gateway:synthetic-db-password@127.0.0.1:{port}/gateway",
        )
        monkeypatch.setenv("LLM_GATEWAY_UPSTREAM_BASE_URL", upstream.base_url("success"))
        key = generate_api_key()
        with TestClient(create_app()) as client:
            response = client.post(CHAT_PATH, json=CHAT, headers=bearer(key))
            assert client.get("/health").status_code == 200
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "authentication_unavailable"
        assert "synthetic-db-password" not in response.text + caplog.text
        assert key not in response.text + caplog.text
        assert upstream.count() == 0


def test_postgres_keys_cli_and_authenticated_chat(
    postgres_settings, allow_rate_limit, monkeypatch, capsys, caplog
):
    name = f"Auth integration {uuid4().hex}"
    created = admin_command(capsys, "create-client", name)
    client_id = created["client_id"]
    first = admin_command(capsys, "issue-key", client_id)
    second = admin_command(capsys, "issue-key", client_id)
    assert first["api_key"] != second["api_key"]
    assert created == {"client_id": client_id, "name": name, "disabled": False, "rpm": 60, "burst": 10}
    assert created in admin_command(capsys, "list-clients")

    async def stored_hashes():
        engine = create_database_engine(Settings())
        try:
            async with create_session_factory(engine)() as session:
                first_row = await session.get(ApiKey, first["key_id"])
                second_row = await session.get(ApiKey, second["key_id"])
                return first_row.key_hash, second_row.key_hash
        finally:
            await engine.dispose()

    assert asyncio.run(stored_hashes()) == tuple(hash_api_key(key["api_key"]) for key in (first, second))

    with mock_upstream() as upstream:
        monkeypatch.setenv("LLM_GATEWAY_UPSTREAM_BASE_URL", upstream.base_url("success"))
        with serve_gateway(create_app()) as base_url, OpenAI(
            base_url=base_url, api_key=first["api_key"], max_retries=0, timeout=20
        ) as sdk:
            assert sdk.chat.completions.create(**CHAT).usage.total_tokens == 7

        with TestClient(create_app()) as client:
            assert client.post(CHAT_PATH, json=CHAT, headers=bearer(second["api_key"])).status_code == 200

            def assert_rejected(key):
                response = client.post(CHAT_PATH, json=CHAT, headers=bearer(key))
                assert response.status_code == 401
                assert response.json()["error"]["code"] == "invalid_api_key"
                assert key not in response.text + caplog.text

            assert_rejected(generate_api_key())
            admin_command(capsys, "revoke-key", first["key_id"])
            assert_rejected(first["api_key"])
            assert client.post(CHAT_PATH, json=CHAT, headers=bearer(second["api_key"])).status_code == 200
            admin_command(capsys, "disable-client", client_id)
            assert_rejected(second["api_key"])
        assert upstream.count() == 3

    assert {**created, "disabled": True} in admin_command(capsys, "list-clients")
    assert main(["issue-key", str(client_id)]) == 1
    refused = capsys.readouterr()
    assert refused.out == ""
    assert "disabled client" in refused.err

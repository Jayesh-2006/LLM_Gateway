import asyncio
import json
import socket
from uuid import uuid4

import pytest
from fastapi import FastAPI, Request
from types import SimpleNamespace
from sqlalchemy.ext.asyncio import AsyncSession

from llm_gateway.admin import main
from llm_gateway.security import auth
from llm_gateway.security.auth import generate_api_key, hash_api_key
from llm_gateway.config import Settings
from llm_gateway.storage.database import create_database_engine, create_session_factory
from llm_gateway.storage.models import ApiKey


def authenticate(headers):
    async def check():
        app = FastAPI()
        settings = Settings()
        engine = create_database_engine(settings) if settings.database_url else None
        if engine:
            app.state.sessions = create_session_factory(engine)
        request = Request({
            "type": "http", "app": app,
            "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        })
        try:
            return await auth.authenticate_client(request, await auth.bearer(request))
        except auth.AuthenticationError as error:
            return SimpleNamespace(status_code=error.status_code, code=error.code, text=str(error))
        finally:
            if engine:
                await engine.dispose()

    return asyncio.run(check())


def bearer(key):
    return {"Authorization": f"Bearer {key}"}


def admin_command(capsys, *args):
    assert main([str(arg) for arg in args]) == 0
    output = capsys.readouterr()
    assert output.err == ""
    return json.loads(output.out)


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Basic invalid"}])
def test_missing_or_malformed_credentials_never_dispatch(headers):
    response = authenticate(headers)
    assert response.status_code == 401
    assert response.code == "invalid_api_key"


def test_database_connection_failure_fails_closed(monkeypatch, caplog):
    with socket.socket() as unavailable:
        unavailable.bind(("127.0.0.1", 0))
        port = unavailable.getsockname()[1]
        monkeypatch.setenv(
            "LLM_GATEWAY_DATABASE_URL",
            f"postgresql+asyncpg://gateway:synthetic-db-password@127.0.0.1:{port}/gateway",
        )
        key = generate_api_key()
        response = authenticate(bearer(key))
        assert response.status_code == 503
        assert response.code == "authentication_unavailable"
        assert "synthetic-db-password" not in response.text + caplog.text
        assert key not in response.text + caplog.text


def test_database_query_timeout_returns_sanitized_503(monkeypatch, caplog):
    async def stalled_query(self, *_args, **_kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            completed.append(True)

    completed = []
    monkeypatch.setattr(auth, "_AUTH_TIMEOUT_SECONDS", 0.05)
    monkeypatch.setattr(AsyncSession, "execute", stalled_query)
    monkeypatch.setenv("LLM_GATEWAY_DATABASE_URL", "postgresql+asyncpg://gateway:fixture@127.0.0.1/gateway")
    key = generate_api_key()
    response = authenticate(bearer(key))
    assert completed == [True]
    assert response.status_code == 503
    assert response.code == "authentication_unavailable"
    assert key not in response.text + caplog.text


def test_postgres_keys_cli_and_authentication(
    postgres_settings, capsys, caplog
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

    assert authenticate(bearer(first["api_key"])).id == client_id

    def assert_rejected(key):
        response = authenticate(bearer(key))
        assert response.status_code == 401
        assert response.code == "invalid_api_key"
        assert key not in response.text + caplog.text

    assert_rejected(generate_api_key())
    admin_command(capsys, "revoke-key", first["key_id"])
    assert_rejected(first["api_key"])
    assert authenticate(bearer(second["api_key"])).id == client_id
    admin_command(capsys, "disable-client", client_id)
    assert_rejected(second["api_key"])


    assert {**created, "disabled": True} in admin_command(capsys, "list-clients")
    assert main(["issue-key", str(client_id)]) == 1
    refused = capsys.readouterr()
    assert refused.out == ""
    assert "disabled client" in refused.err

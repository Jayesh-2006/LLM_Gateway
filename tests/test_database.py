import asyncio
import os
import secrets
from datetime import datetime, timezone

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from llm_gateway.config import Settings
from llm_gateway.storage.database import create_database_engine, create_session_factory, database_url
from llm_gateway.storage.models import ApiKey, Client


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (None, "required"),
        ("not-a-url-with-local-secret", "not a valid database URL"),
        ("postgresql://gateway:local-secret@127.0.0.1/gateway", "must use postgresql"),
    ],
)
def test_database_url_errors_hide_credentials(value, error):
    settings = Settings(database_url=value, _env_file=None)
    with pytest.raises(ValueError, match=error) as caught:
        database_url(settings)
    assert "local-secret" not in str(caught.value)


def test_postgres_models_and_session_cleanup(monkeypatch):
    test_url = os.environ.get("LLM_GATEWAY_TEST_DATABASE_URL")
    if not test_url:
        pytest.skip("Set LLM_GATEWAY_TEST_DATABASE_URL to a disposable migrated PostgreSQL database")
    monkeypatch.setenv("LLM_GATEWAY_DATABASE_URL", test_url)

    async def check_database():
        engine = create_database_engine(Settings(_env_file=None))
        sessions = create_session_factory(engine)
        key_hash = secrets.token_hex(32)
        try:
            async with sessions() as session:
                client = Client(name="Phase 1.3A validation")
                session.add(client)
                await session.flush()
                key = ApiKey(client_id=client.id, key_hash=key_hash)
                session.add(key)
                await session.flush()
                await session.refresh(key)
                assert client.created_at.utcoffset() is not None
                assert key.created_at.utcoffset() is not None
                assert key.revoked_at is None
                revoked_at = datetime.now(timezone.utc)
                key.revoked_at = revoked_at
                await session.flush()
                await session.refresh(key)
                assert key.revoked_at == revoked_at

                with pytest.raises(IntegrityError):
                    async with session.begin_nested():
                        session.add(ApiKey(client_id=client.id, key_hash=key_hash))
                        await session.flush()

            assert engine.pool.checkedout() == 0
            with pytest.raises(IntegrityError):
                async with sessions() as session:
                    assert await session.scalar(select(ApiKey).where(ApiKey.key_hash == key_hash)) is None
                    session.add(ApiKey(client_id=-1, key_hash=key_hash))
                    await session.flush()
            assert engine.pool.checkedout() == 0
        finally:
            await engine.dispose()

    asyncio.run(check_database())

from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from ..config import Settings


def database_url(settings: Settings) -> URL:
    if settings.database_url is None:
        raise ValueError("LLM_GATEWAY_DATABASE_URL is required for database operations")

    try:
        url = make_url(settings.database_url.get_secret_value())
    except (ArgumentError, ValueError):
        raise ValueError("LLM_GATEWAY_DATABASE_URL is not a valid database URL") from None
    if url.drivername != "postgresql+asyncpg":
        raise ValueError("LLM_GATEWAY_DATABASE_URL must use postgresql+asyncpg")
    return url


def create_database_engine(settings: Settings) -> AsyncEngine:
    return create_async_engine(database_url(settings), pool_pre_ping=True, hide_parameters=True)


def create_session_factory(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)

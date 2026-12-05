import asyncio
import hashlib
import re
import secrets
from dataclasses import dataclass
from typing import Annotated

from asyncpg import InterfaceError, PostgresError
from fastapi import Request, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from .models import ApiKey, Client
from .tracing import DISABLED_TRACING, span_outcome


bearer = HTTPBearer(auto_error=False, scheme_name="GatewayAPIKey")
_BEARER_TOKEN = re.compile(r"[a-zA-Z0-9._~+/-]+={0,2}")
_AUTH_TIMEOUT_SECONDS = 5.0


class AuthenticationError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


@dataclass(frozen=True)
class AuthenticatedClient:
    id: int
    rpm: int
    burst: int


def generate_api_key() -> str:
    return "gw_" + secrets.token_urlsafe(32)


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


async def authenticate_client(
    request: Request,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Security(bearer)],
) -> AuthenticatedClient:
    tracing = getattr(request.app.state, "tracing", DISABLED_TRACING)
    with tracing.span("gateway.authenticate") as span:
        try:
            client = await _authenticate_client(request, credentials)
        except AuthenticationError as error:
            outcome = "rejected" if error.status_code == 401 else "unavailable"
            span_outcome(span, outcome, error.code)
            raise
        span_outcome(span, "admitted")
        return client


async def _authenticate_client(
    request: Request, credentials: HTTPAuthorizationCredentials | None
) -> AuthenticatedClient:
    if (
        credentials is None
        or len(request.headers.getlist("authorization")) != 1
        or len(credentials.credentials) > 256
        or not _BEARER_TOKEN.fullmatch(credentials.credentials)
    ):
        raise AuthenticationError(401, "invalid_api_key", "A valid gateway API key is required.")

    sessions: async_sessionmaker[AsyncSession] | None = getattr(request.app.state, "sessions", None)
    if sessions is None:
        raise AuthenticationError(503, "authentication_unavailable", "Authentication is unavailable.")

    query = (
        select(Client.id, Client.rate_limit_rpm, Client.rate_limit_burst)
        .join(ApiKey, ApiKey.client_id == Client.id)
        .where(
            ApiKey.key_hash == hash_api_key(credentials.credentials),
            ApiKey.revoked_at.is_(None),
            Client.disabled_at.is_(None),
        )
    )
    try:
        async with asyncio.timeout(_AUTH_TIMEOUT_SECONDS), sessions() as session:
            row = (await session.execute(query)).one_or_none()
    except (SQLAlchemyError, PostgresError, InterfaceError, OSError):
        raise AuthenticationError(
            503, "authentication_unavailable", "Authentication is unavailable."
        ) from None

    if row is None:
        raise AuthenticationError(401, "invalid_api_key", "A valid gateway API key is required.")

    client = AuthenticatedClient(*row)
    request.state.client_id = client.id
    return client

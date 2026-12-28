"""Local administrative commands for gateway clients and API keys."""

import argparse
import asyncio
import json
import re
import sys
from datetime import UTC, date, datetime

from asyncpg import InterfaceError, PostgresError
from pydantic_settings import SettingsError
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from .storage.accounting import current_budget_period, reconcile_attempt, usage_attempts, usage_summary
from .security.auth import generate_api_key, hash_api_key
from .config import Settings
from .storage.database import create_database_engine, create_session_factory
from .storage.models import (
    DEFAULT_RATE_LIMIT_BURST,
    DEFAULT_RATE_LIMIT_RPM,
    MAX_MONTHLY_BUDGET_PICOUSD,
    MAX_RATE_LIMIT_BURST,
    MAX_RATE_LIMIT_RPM,
    ApiKey,
    Client,
)


class AdminError(Exception):
    """An administrative error that can be printed to the terminal."""


def _client_name(value: str) -> str:
    name = value.strip()
    if not 1 <= len(name) <= 128 or not name.isprintable():
        raise argparse.ArgumentTypeError("Client name must contain 1 to 128 printable characters.")
    return name


def _record_id(value: str) -> int:
    try:
        record_id = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("Expected a positive PostgreSQL integer ID.") from None
    if not 1 <= record_id <= 2_147_483_647:
        raise argparse.ArgumentTypeError("Expected a positive PostgreSQL integer ID.")
    return record_id


def _usd(value: str) -> int:
    if re.fullmatch(r"[0-9]{1,7}(?:\.[0-9]{1,12})?", value):
        whole, _, fraction = value.partition(".")
        picousd = int(whole) * 10**12 + int(fraction.ljust(12, "0"))
        if picousd <= MAX_MONTHLY_BUDGET_PICOUSD:
            return picousd
    raise argparse.ArgumentTypeError("Use 0 to 1000000 USD with up to 12 decimal places.")


def _budget(value: str) -> int | None:
    return None if value == "unlimited" else _usd(value)


def _period(value: str) -> date:
    try:
        return date.fromisoformat(value + "-01")
    except ValueError:
        raise argparse.ArgumentTypeError("Use a UTC month in YYYY-MM format.") from None


def _request_id(value: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{32}", value):
        raise argparse.ArgumentTypeError("Use the 32-character gateway request ID.")
    return value


def _attempt_id(value: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{32}-[1-9][0-9]{0,14}", value):
        raise argparse.ArgumentTypeError("Use the attempt ID reported by the usage command.")
    return value


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create-client", help="Create a client")
    create.add_argument("name", type=_client_name)
    create.add_argument("--rpm", type=int, default=DEFAULT_RATE_LIMIT_RPM)
    create.add_argument("--burst", type=int, default=DEFAULT_RATE_LIMIT_BURST)
    create.add_argument("--monthly-usd", type=_budget)
    commands.add_parser("list-clients", help="List client IDs, names, and states")
    issue = commands.add_parser("issue-key", help="Issue and display a new API key")
    issue.add_argument("client_id", type=_record_id)
    revoke = commands.add_parser("revoke-key", help="Revoke an API key by ID")
    revoke.add_argument("key_id", type=_record_id)
    disable = commands.add_parser("disable-client", help="Disable a client")
    disable.add_argument("client_id", type=_record_id)
    limits = commands.add_parser("set-rate-limit", help="Update a client's request rate and burst")
    limits.add_argument("client_id", type=_record_id)
    limits.add_argument("--rpm", type=int, required=True)
    limits.add_argument("--burst", type=int, required=True)
    budget = commands.add_parser("set-budget", help="Set a client's UTC monthly budget")
    budget.add_argument("client_id", type=_record_id)
    budget.add_argument("--monthly-usd", type=_budget, required=True)
    usage = commands.add_parser("usage", help="Show UTC monthly usage or the attempts for a request")
    usage.add_argument("client_id", type=_record_id)
    filters = usage.add_mutually_exclusive_group()
    filters.add_argument("--month", type=_period)
    filters.add_argument("--request-id", type=_request_id)
    reconcile = commands.add_parser("reconcile-attempt", help="Record a verified cost for an unresolved attempt")
    reconcile.add_argument("client_id", type=_record_id)
    reconcile.add_argument("attempt_id", type=_attempt_id)
    reconcile.add_argument("--cost-usd", type=_usd, required=True)
    reconcile.add_argument("--reason", required=True)
    args = parser.parse_args(argv)
    if args.command in {"create-client", "set-rate-limit"}:
        if not 1 <= args.rpm <= MAX_RATE_LIMIT_RPM or not 1 <= args.burst <= MAX_RATE_LIMIT_BURST:
            parser.error(f"--rpm must be 1 to {MAX_RATE_LIMIT_RPM} and --burst must be 1 to {MAX_RATE_LIMIT_BURST}.")
    return args


def _client_info(client: Client) -> dict:
    info = {
        "client_id": client.id,
        "name": client.name,
        "disabled": client.disabled_at is not None,
        "rpm": client.rate_limit_rpm,
        "burst": client.rate_limit_burst,
    }
    if client.monthly_budget_picousd is not None:
        info["monthly_budget_picousd"] = client.monthly_budget_picousd
    return info


async def _apply_command(session: AsyncSession, args: argparse.Namespace) -> dict | list[dict]:
    if args.command == "create-client":
        client = Client(
            name=args.name, rate_limit_rpm=args.rpm, rate_limit_burst=args.burst,
            monthly_budget_picousd=args.monthly_usd,
        )
        session.add(client)
        await session.flush()
        return _client_info(client)

    if args.command == "list-clients":
        clients = await session.scalars(select(Client).order_by(Client.id))
        return [_client_info(client) for client in clients]

    if args.command == "revoke-key":
        key = await session.get(ApiKey, args.key_id, with_for_update=True)
        if key is None:
            raise AdminError("API key not found.")
        if key.revoked_at is None:
            key.revoked_at = datetime.now(UTC)
        return {"key_id": key.id, "revoked": True}

    if args.command == "usage":
        client = await session.get(Client, args.client_id)
        if client is None:
            raise AdminError("Client not found.")
        if args.request_id is not None:
            return await usage_attempts(session, args.client_id, args.request_id)
        summary = await usage_summary(session, args.client_id, args.month or current_budget_period())
        return {**summary, "monthly_budget_picousd": client.monthly_budget_picousd}

    if args.command == "reconcile-attempt":
        try:
            return await reconcile_attempt(
                session, args.client_id, args.attempt_id, args.cost_usd, args.reason,
            )
        except ValueError as error:
            raise AdminError(str(error)) from None

    # Serialize client updates with key issuance and budget reservation.
    client = await session.get(Client, args.client_id, with_for_update=True)
    if client is None:
        raise AdminError("Client not found.")

    if args.command == "disable-client":
        if client.disabled_at is None:
            client.disabled_at = datetime.now(UTC)
        return {"client_id": client.id, "disabled": True}
    if args.command == "set-rate-limit":
        client.rate_limit_rpm = args.rpm
        client.rate_limit_burst = args.burst
        return _client_info(client)
    if args.command == "set-budget":
        client.monthly_budget_picousd = args.monthly_usd
        return {**_client_info(client), "monthly_budget_picousd": client.monthly_budget_picousd}

    if client.disabled_at is not None:
        raise AdminError("Cannot issue a key for a disabled client.")
    plaintext = generate_api_key()
    key = ApiKey(client_id=client.id, key_hash=hash_api_key(plaintext))
    session.add(key)
    await session.flush()
    return {"key_id": key.id, "client_id": client.id, "api_key": plaintext}


async def _run_command(args: argparse.Namespace) -> dict | list[dict]:
    try:
        engine = create_database_engine(Settings())
    except (SettingsError, ValueError):
        raise AdminError("Check LLM_GATEWAY_DATABASE_URL and gateway settings.") from None

    try:
        sessions = create_session_factory(engine)
        async with sessions.begin() as session:
            result = await _apply_command(session, args)
        return result
    finally:
        await engine.dispose()


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    try:
        result = asyncio.run(_run_command(args))
    except AdminError as error:
        print(error, file=sys.stderr)
        return 1
    except (OSError, InterfaceError, PostgresError, SQLAlchemyError):
        print("Database operation failed. Check PostgreSQL and migrations.", file=sys.stderr)
        return 1

    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

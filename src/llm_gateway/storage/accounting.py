"""Reserve and settle per-client exposure in short PostgreSQL transactions."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from asyncpg import InterfaceError, PostgresError
from sqlalchemy import event, func, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from llm_gateway.config import Deployment, Pricing
from llm_gateway.contracts import ChatRequest
from llm_gateway.storage.models import MAX_MONTHLY_BUDGET_PICOUSD, Client, UsageAttempt


_DATABASE_TIMEOUT_SECONDS = 5.0
_STALE_RESERVATION_AGE = timedelta(minutes=5)


class BudgetError(Exception):
    def __init__(self, status_code: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


@dataclass(frozen=True)
class UsageReceipt:
    usage: dict[str, int] | None
    cost_picousd: int | None
    state: str


def current_budget_period() -> date:
    return datetime.now(UTC).date().replace(day=1)


def _estimate_cost(body: ChatRequest, price: Pricing) -> int:
    # The normal loopback fixtures report five prompt tokens and two output tokens.
    # Allow for the submitted text, role and chat framing as well as the requested output cap.
    message_tokens = sum(
        len(message.content.encode("utf-8", errors="surrogatepass")) + len(message.role) + 8
        for message in body.messages
    )
    input_tokens = max(5, message_tokens + 8)
    output_tokens = max(2, body.max_tokens)
    return (
        input_tokens * price.input_microusd_per_million
        + output_tokens * price.output_microusd_per_million
    )


async def _usage_totals(session: AsyncSession, client_id: int, period: date) -> dict[str, int]:
    row = UsageAttempt
    held = row.state.in_(("pending", "unresolved"))
    totals = select(
        func.coalesce(func.sum(row.cost_picousd).filter(row.state == "recorded"), 0).label("recorded_cost_picousd"),
        func.coalesce(func.sum(row.cost_picousd).filter(row.state == "reconciled"), 0).label("reconciled_cost_picousd"),
        func.coalesce(func.sum(row.reserved_picousd).filter(held), 0).label("reserved_picousd"),
        func.count().filter(held, row.reserved_picousd.is_(None)).label("unbounded_attempts"),
        func.count().filter(row.state == "pending").label("pending_attempts"),
        func.count().filter(row.state == "unresolved").label("unresolved_attempts"),
        func.coalesce(func.sum(row.input_tokens), 0).label("input_tokens"),
        func.coalesce(func.sum(row.output_tokens), 0).label("output_tokens"),
        func.coalesce(func.sum(row.total_tokens), 0).label("total_tokens"),
        func.count().label("attempts"),
    ).where(row.client_id == client_id, row.period == period)
    return {key: int(value) for key, value in (await session.execute(totals)).mappings().one().items()}


class Accounting:
    def __init__(self, sessions: async_sessionmaker[AsyncSession], client_id: int, request_id: str):
        self.sessions = sessions
        self.client_id = client_id
        self.request_id = request_id
        self.period = current_budget_period()

    @asynccontextmanager
    async def _transaction(self) -> AsyncIterator[AsyncSession]:
        try:
            async with asyncio.timeout(_DATABASE_TIMEOUT_SECONDS), self.sessions.begin() as session:
                yield session
        except (InterfaceError, OSError, PostgresError, SQLAlchemyError, TimeoutError):
            raise BudgetError(503, "accounting_unavailable", "Usage accounting is unavailable.") from None

    async def _lock_client(self, session: AsyncSession) -> Client:
        client = await session.get(Client, self.client_id, with_for_update=True)
        if client is None:
            raise BudgetError(503, "accounting_unavailable", "Usage accounting is unavailable.")
        return client

    async def reserve(
        self, deployment: Deployment, price: Pricing | None, body: ChatRequest, *, attempt_id: str
    ) -> str:
        estimate = None if price is None else _estimate_cost(body, price)
        inserted = False
        try:
            async with self._transaction() as session:
                # Serialize reservations and settlement for this client. The aggregate reads after the lock.
                client = await self._lock_client(session)
                budget = client.monthly_budget_picousd
                if budget is not None:
                    if estimate is None:
                        raise BudgetError(503, "budget_unpriceable", "The deployment has no configured price.")
                    totals = await _usage_totals(session, self.client_id, self.period)
                    if totals["unbounded_attempts"]:
                        raise BudgetError(
                            503, "budget_unpriceable", "The client has unresolved costs without a reservation."
                        )
                    committed = totals["recorded_cost_picousd"] + totals["reconciled_cost_picousd"]
                    if committed + totals["reserved_picousd"] + estimate > budget:
                        raise BudgetError(429, "budget_exhausted", "The client's monthly budget was reached.")

                attempt = UsageAttempt(
                    attempt_id=attempt_id,
                    client_id=self.client_id,
                    request_id=self.request_id,
                    period=self.period,
                    deployment=deployment.name,
                    model=deployment.model,
                    state="pending",
                    reserved_picousd=estimate,
                    input_price_picousd_per_token=None if price is None else price.input_microusd_per_million,
                    output_price_picousd_per_token=None if price is None else price.output_microusd_per_million,
                )
                session.add(attempt)
                # A successful flush proves this call inserted the row, even if commit acknowledgement is lost.
                await session.flush()
                inserted = True
        except (BudgetError, asyncio.CancelledError) as error:
            if inserted:
                # The transaction has exited and the reservation never returned to the dispatcher.
                # Keep this recovery bounded by the normal settlement deadline.
                recovery = asyncio.create_task(self.settle(
                    attempt_id,
                    dispatched=False,
                    usage=None,
                    outcome="not_dispatched",
                    error_code=error.code if isinstance(error, BudgetError) else "reservation_interrupted",
                    confirmed_unbilled=False,
                    missing_ok=True,
                ))
                try:
                    await asyncio.shield(recovery)
                except BudgetError:
                    # If the database is still unavailable, leave any hold for reconciliation.
                    pass
                except asyncio.CancelledError:
                    await asyncio.gather(recovery, return_exceptions=True)
                    raise
            raise
        return attempt_id

    async def settle(
        self,
        reservation: str,
        *,
        dispatched: bool,
        usage: dict[str, int] | None,
        outcome: str,
        error_code: str | None,
        confirmed_unbilled: bool,
        on_commit: Callable[[UsageReceipt], None] | None = None,
        missing_ok: bool = False,
    ) -> UsageReceipt | None:
        async with self._transaction() as session:
            await self._lock_client(session)
            row = await session.get(UsageAttempt, reservation)
            if row is None and missing_ok:
                return None
            if row is None or row.client_id != self.client_id or row.request_id != self.request_id:
                raise BudgetError(503, "accounting_unavailable", "Usage accounting is unavailable.")
            if row.state != "pending":
                return None

            row.dispatched = dispatched
            row.outcome = outcome
            row.error_code = error_code
            row.settled_at = datetime.now(UTC)
            row.state = "unresolved"

            if usage is not None:
                row.input_tokens = usage["prompt_tokens"]
                row.output_tokens = usage["completion_tokens"]
                row.total_tokens = usage["total_tokens"]
                # Preserve unexplained totals because the split may omit separately priced categories.
                if (
                    row.input_tokens + row.output_tokens == row.total_tokens
                    and row.input_price_picousd_per_token is not None
                    and row.output_price_picousd_per_token is not None
                ):
                    row.cost_picousd = (
                        row.input_tokens * row.input_price_picousd_per_token
                        + row.output_tokens * row.output_price_picousd_per_token
                    )
                    row.state = "recorded"
            elif not dispatched or confirmed_unbilled:
                row.cost_picousd = 0
                row.state = "released"

            receipt = UsageReceipt(usage, row.cost_picousd if row.state == "recorded" else None, row.state)
            if on_commit is not None:
                # SQLAlchemy can finish its shielded commit after the caller's deadline.
                event.listen(session.sync_session, "after_commit", lambda _: on_commit(receipt), once=True)
            return receipt


async def usage_summary(session: AsyncSession, client_id: int, period: date) -> dict:
    return {"client_id": client_id, "period": period.isoformat(), **await _usage_totals(session, client_id, period)}


def _attempt_details(row: UsageAttempt) -> dict:
    return {
        "attempt_id": row.attempt_id,
        "request_id": row.request_id,
        "deployment": row.deployment,
        "model": row.model,
        "period": row.period.isoformat(),
        "state": row.state,
        "outcome": row.outcome,
        "dispatched": row.dispatched,
        "error_code": row.error_code,
        "input_tokens": row.input_tokens,
        "output_tokens": row.output_tokens,
        "total_tokens": row.total_tokens,
        "input_price_picousd_per_token": row.input_price_picousd_per_token,
        "output_price_picousd_per_token": row.output_price_picousd_per_token,
        "reserved_picousd": row.reserved_picousd,
        "cost_picousd": row.cost_picousd,
        "created_at": row.created_at.isoformat(),
        "settled_at": row.settled_at.isoformat() if row.settled_at is not None else None,
        "reconciled_at": row.reconciled_at.isoformat() if row.reconciled_at is not None else None,
        "reconciliation_reason": row.reconciliation_reason,
    }


async def usage_attempts(session: AsyncSession, client_id: int, request_id: str) -> list[dict]:
    query = (
        select(UsageAttempt)
        .where(UsageAttempt.client_id == client_id, UsageAttempt.request_id == request_id)
        .order_by(UsageAttempt.created_at, UsageAttempt.attempt_id)
    )
    rows = await session.scalars(query)
    return [_attempt_details(row) for row in rows]


async def reconcile_attempt(
    session: AsyncSession, client_id: int, attempt_id: str, cost_picousd: int, reason: str
) -> dict:
    reason = reason.strip()
    if not 1 <= len(reason) <= 256 or not reason.isprintable():
        raise ValueError("Reconciliation reason must contain 1 to 256 printable characters.")
    if not 0 <= cost_picousd <= MAX_MONTHLY_BUDGET_PICOUSD:
        raise ValueError("Reconciliation cost is outside the supported range.")
    if await session.get(Client, client_id, with_for_update=True) is None:
        raise ValueError("Client not found.")
    row = await session.get(UsageAttempt, attempt_id)
    if row is None or row.client_id != client_id:
        raise ValueError("Usage attempt not found.")
    if row.state not in {"pending", "unresolved"}:
        raise ValueError("Only pending or unresolved usage can be reconciled.")

    now = await session.scalar(select(func.clock_timestamp()))
    if row.state == "pending" and now - row.created_at < _STALE_RESERVATION_AGE:
        raise ValueError("A pending reservation can be reconciled after five minutes.")
    row.state = "reconciled"
    row.cost_picousd = cost_picousd
    row.reconciled_at = now
    row.reconciliation_reason = reason
    return _attempt_details(row)

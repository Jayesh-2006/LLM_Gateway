from datetime import date, datetime

from sqlalchemy import BigInteger, CheckConstraint, DateTime, ForeignKey, Index, String, Text, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


DEFAULT_RATE_LIMIT_RPM = 60
DEFAULT_RATE_LIMIT_BURST = 10
MAX_RATE_LIMIT_RPM = 60_000
MAX_RATE_LIMIT_BURST = 10_000
MAX_MONTHLY_BUDGET_PICOUSD = 10**18


class Base(DeclarativeBase):
    pass


class Client(Base):
    __tablename__ = "clients"
    __table_args__ = (
        CheckConstraint(f"rate_limit_rpm BETWEEN 1 AND {MAX_RATE_LIMIT_RPM}", name="ck_clients_rate_limit_rpm"),
        CheckConstraint(
            f"rate_limit_burst BETWEEN 1 AND {MAX_RATE_LIMIT_BURST}", name="ck_clients_rate_limit_burst"
        ),
        CheckConstraint(
            f"monthly_budget_picousd BETWEEN 0 AND {MAX_MONTHLY_BUDGET_PICOUSD}",
            name="ck_clients_monthly_budget_picousd",
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(128))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    disabled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    rate_limit_rpm: Mapped[int] = mapped_column(server_default=str(DEFAULT_RATE_LIMIT_RPM))
    rate_limit_burst: Mapped[int] = mapped_column(server_default=str(DEFAULT_RATE_LIMIT_BURST))
    monthly_budget_picousd: Mapped[int | None] = mapped_column(BigInteger)


class ApiKey(Base):
    __tablename__ = "api_keys"

    id: Mapped[int] = mapped_column(primary_key=True)
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"), index=True)
    key_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class UsageAttempt(Base):
    __tablename__ = "usage_attempts"
    __table_args__ = (
        CheckConstraint(
            "state IN ('pending', 'recorded', 'released', 'unresolved', 'reconciled')",
            name="ck_usage_attempt_state",
        ),
        CheckConstraint("reserved_picousd >= 0 AND cost_picousd >= 0", name="ck_usage_attempt_money"),
        Index("ix_usage_attempts_client_period", "client_id", "period"),
        Index("ix_usage_attempts_client_request", "client_id", "request_id"),
    )

    attempt_id: Mapped[str] = mapped_column(String(48), primary_key=True)
    request_id: Mapped[str] = mapped_column(String(32))
    client_id: Mapped[int] = mapped_column(ForeignKey("clients.id"))
    period: Mapped[date]
    deployment: Mapped[str] = mapped_column(String(64))
    model: Mapped[str] = mapped_column(Text)
    state: Mapped[str] = mapped_column(String(16))
    reserved_picousd: Mapped[int | None] = mapped_column(BigInteger)
    cost_picousd: Mapped[int | None] = mapped_column(BigInteger)
    input_price_picousd_per_token: Mapped[int | None]
    output_price_picousd_per_token: Mapped[int | None]
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    total_tokens: Mapped[int | None]
    dispatched: Mapped[bool | None]
    outcome: Mapped[str | None] = mapped_column(String(24))
    error_code: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reconciled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    reconciliation_reason: Mapped[str | None] = mapped_column(String(256))

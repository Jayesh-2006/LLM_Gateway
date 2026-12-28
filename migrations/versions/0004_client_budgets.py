"""Add monthly client budgets and durable per-attempt accounting."""

import sqlalchemy as sa
from alembic import op


revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("clients", sa.Column("monthly_budget_picousd", sa.BigInteger()))
    op.create_check_constraint(
        "ck_clients_monthly_budget_picousd",
        "clients",
        "monthly_budget_picousd BETWEEN 0 AND 1000000000000000000",
    )
    op.create_table(
        "usage_attempts",
        sa.Column("attempt_id", sa.String(48), primary_key=True),
        sa.Column("request_id", sa.String(32), nullable=False),
        sa.Column("client_id", sa.Integer(), sa.ForeignKey("clients.id"), nullable=False),
        sa.Column("period", sa.Date(), nullable=False),
        sa.Column("deployment", sa.String(64), nullable=False),
        sa.Column("model", sa.Text(), nullable=False),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column("reserved_picousd", sa.BigInteger()),
        sa.Column("cost_picousd", sa.BigInteger()),
        sa.Column("input_price_picousd_per_token", sa.Integer()),
        sa.Column("output_price_picousd_per_token", sa.Integer()),
        sa.Column("input_tokens", sa.Integer()),
        sa.Column("output_tokens", sa.Integer()),
        sa.Column("total_tokens", sa.Integer()),
        sa.Column("dispatched", sa.Boolean()),
        sa.Column("outcome", sa.String(24)),
        sa.Column("error_code", sa.String(64)),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("settled_at", sa.DateTime(timezone=True)),
        sa.Column("reconciled_at", sa.DateTime(timezone=True)),
        sa.Column("reconciliation_reason", sa.String(256)),
        sa.CheckConstraint(
            "state IN ('pending', 'recorded', 'released', 'unresolved', 'reconciled')",
            name="ck_usage_attempt_state",
        ),
        sa.CheckConstraint("reserved_picousd >= 0 AND cost_picousd >= 0", name="ck_usage_attempt_money"),
    )
    op.create_index("ix_usage_attempts_client_period", "usage_attempts", ["client_id", "period"])
    op.create_index("ix_usage_attempts_client_request", "usage_attempts", ["client_id", "request_id"])


def downgrade() -> None:
    op.drop_table("usage_attempts")
    op.drop_constraint("ck_clients_monthly_budget_picousd", "clients", type_="check")
    op.drop_column("clients", "monthly_budget_picousd")

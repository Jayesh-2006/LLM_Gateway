"""Store each client's request rate and burst limit."""

import sqlalchemy as sa
from alembic import op


revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("clients", sa.Column("rate_limit_rpm", sa.Integer(), server_default="60", nullable=False))
    op.add_column("clients", sa.Column("rate_limit_burst", sa.Integer(), server_default="10", nullable=False))
    op.create_check_constraint("ck_clients_rate_limit_rpm", "clients", "rate_limit_rpm BETWEEN 1 AND 60000")
    op.create_check_constraint(
        "ck_clients_rate_limit_burst", "clients", "rate_limit_burst BETWEEN 1 AND 10000"
    )


def downgrade() -> None:
    op.drop_constraint("ck_clients_rate_limit_burst", "clients", type_="check")
    op.drop_constraint("ck_clients_rate_limit_rpm", "clients", type_="check")
    op.drop_column("clients", "rate_limit_burst")
    op.drop_column("clients", "rate_limit_rpm")

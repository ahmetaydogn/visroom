"""Gözlemin son durum zamanını sakla. Eski satırlar boş kalır."""

import sqlalchemy as sa
from alembic import op

revision = "0006_status_at"
down_revision = "0005_book_candidates"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("observations", sa.Column("status_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column("observations", "status_at")

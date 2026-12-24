"""Gözlemde raftan okunan kitap önerilerini sakla. Eski gözlemler boş kalır."""

import sqlalchemy as sa
from alembic import op

revision = "0005_book_candidates"
down_revision = "0004_reference_bbox"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("observations", sa.Column("book_candidates", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("observations", "book_candidates")

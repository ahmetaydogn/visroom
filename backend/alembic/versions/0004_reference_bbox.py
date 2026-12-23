"""Referans kesitinin özgün fotoğraftaki kutusunu sakla. Eski kayıtlar boş kalır."""

import sqlalchemy as sa
from alembic import op

revision = "0004_reference_bbox"
down_revision = "0003_fk_indexes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("item_references", sa.Column("bbox", sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column("item_references", "bbox")

"""Aynı türden mobilyaları ayırt etmek için çapanın karesini ve kutusunu sakla."""

import sqlalchemy as sa
from alembic import op

revision = "0007_anchor_photo"
down_revision = "0006_status_at"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("anchors", sa.Column("image_path", sa.String(length=500), nullable=True))
    op.add_column("anchors", sa.Column("bbox", sa.JSON(none_as_null=True), nullable=True))


def downgrade() -> None:
    op.drop_column("anchors", "bbox")
    op.drop_column("anchors", "image_path")

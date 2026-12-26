"""Bulut yanıt vermediği için yerel modelle yapılan taramayı ve yüklerken seçilen yerel modeli sakla."""

import sqlalchemy as sa
from alembic import op

revision = "0008_local_fallback"
down_revision = "0007_anchor_photo"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("observations", sa.Column("local_fallback", sa.Boolean(), server_default=sa.false(), nullable=False))
    op.add_column("observations", sa.Column("large_local_model", sa.Boolean(), server_default=sa.false(), nullable=False))


def downgrade() -> None:
    op.drop_column("observations", "large_local_model")
    op.drop_column("observations", "local_fallback")

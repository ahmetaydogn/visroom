"""Görülme kaydına isteğe bağlı kanıt karesi ekle."""

import sqlalchemy as sa
from alembic import op

revision = "0002_sighting_evidence"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("sightings") as batch:
        batch.add_column(sa.Column("evidence_path", sa.String(500), nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("sightings") as batch:
        batch.drop_column("evidence_path")

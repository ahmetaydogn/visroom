"""Sık sorgulanan yabancı anahtarlara indeks ekle. PostgreSQL bunları kendiliğinden oluşturmaz."""

from alembic import op

revision = "0003_fk_indexes"
down_revision = "0002_sighting_evidence"
branch_labels = None
depends_on = None

INDEXES = [
    ("ix_sightings_observation_id", "sightings", "observation_id"),
    ("ix_item_references_item_id", "item_references", "item_id"),
    ("ix_anchors_room_id", "anchors", "room_id"),
]


def upgrade() -> None:
    for name, table, column in INDEXES:
        op.create_index(name, table, [column])


def downgrade() -> None:
    for name, table, _ in reversed(INDEXES):
        op.drop_index(name, table_name=table)

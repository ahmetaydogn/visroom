"""Eski create_all kurulumuyla aynı başlangıç şeması."""

from alembic import op
from pgvector.sqlalchemy import Vector
import sqlalchemy as sa

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None

# Sonraki model ve ayar değişiklikleri ilk sürümün vektör boyutunu ve enum değerlerini değiştirmesin.
INITIAL_EMBED_DIM = 384
observation_source = sa.Enum("photo", "video", "voice", "manual", name="observationsource")
relation = sa.Enum("on", "under", "next_to", "inside", "near", name="relation")


def upgrade() -> None:
    if op.get_bind().dialect.name == "postgresql":
        op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "rooms",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(120), nullable=False, unique=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "anchors",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("room_id", sa.Integer, sa.ForeignKey("rooms.id"), nullable=False),
        sa.Column("name", sa.String(120), nullable=False),
        sa.Column("detector_prompt", sa.String(80), nullable=False),
        sa.Column("shelf_levels", sa.Integer),
        sa.Column("embedding", Vector(INITIAL_EMBED_DIM)),
    )
    op.create_table(
        "items",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("detector_prompt", sa.String(80), nullable=False),
        sa.Column("aliases", sa.JSON, nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "item_references",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("item_id", sa.Integer, sa.ForeignKey("items.id"), nullable=False),
        sa.Column("image_path", sa.String(500), nullable=False),
        sa.Column("embedding", Vector(INITIAL_EMBED_DIM)),
    )
    op.create_table(
        "stacks",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("name", sa.String(120), nullable=False),
    )
    op.create_table(
        "stack_members",
        sa.Column("stack_id", sa.Integer, sa.ForeignKey("stacks.id"), primary_key=True),
        sa.Column("item_id", sa.Integer, sa.ForeignKey("items.id"), primary_key=True),
        sa.Column("position", sa.Integer, nullable=False),
    )
    op.create_table(
        "observations",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("room_id", sa.Integer, sa.ForeignKey("rooms.id")),
        sa.Column("source", observation_source, nullable=False),
        sa.Column("image_path", sa.String(500)),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("error", sa.String(1000)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_table(
        "sightings",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("item_id", sa.Integer, sa.ForeignKey("items.id"), nullable=False),
        sa.Column("observation_id", sa.Integer, sa.ForeignKey("observations.id"), nullable=False),
        sa.Column("anchor_id", sa.Integer, sa.ForeignKey("anchors.id")),
        sa.Column("stack_id", sa.Integer, sa.ForeignKey("stacks.id")),
        sa.Column("relation", relation),
        sa.Column("detail", sa.JSON, nullable=False),
        sa.Column("bbox", sa.JSON),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("seen_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_sightings_item_id", "sightings", ["item_id"])
    op.create_index("ix_sightings_seen_at", "sightings", ["seen_at"])


def downgrade() -> None:
    op.drop_index("ix_sightings_seen_at", table_name="sightings")
    op.drop_index("ix_sightings_item_id", table_name="sightings")
    op.drop_table("sightings")
    op.drop_table("observations")
    op.drop_table("stack_members")
    op.drop_table("stacks")
    op.drop_table("item_references")
    op.drop_table("items")
    op.drop_table("anchors")
    op.drop_table("rooms")

    connection = op.get_bind()
    if connection.dialect.name == "postgresql":
        relation.drop(connection, checkfirst=False)
        observation_source.drop(connection, checkfirst=False)

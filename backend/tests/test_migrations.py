"""Boş kurulum ve eski create_all veritabanından kayıpsız geçiş."""

import logging
from io import StringIO
from pathlib import Path

import pytest
from alembic import command
from sqlalchemy import create_engine, inspect, select, text
from sqlalchemy.orm import Session

from app.db import Base, alembic_config, init_db
from app.models import (
    EMBED_DIM,
    Anchor,
    Item,
    ItemReference,
    Observation,
    ObservationSource,
    Relation,
    Room,
    Sighting,
    Stack,
    StackMember,
)

TABLES = {
    "rooms", "anchors", "items", "item_references",
    "stacks", "stack_members", "observations", "sightings",
}


@pytest.fixture
def eng():
    engine = create_engine("sqlite://")
    try:
        yield engine
    finally:
        engine.dispose()


def _assert_schema(eng):
    inspector = inspect(eng)
    assert set(inspector.get_table_names()) == TABLES | {"alembic_version"}
    assert {i["name"]: i["column_names"] for i in inspector.get_indexes("sightings")} == {
        "ix_sightings_item_id": ["item_id"],
        "ix_sightings_seen_at": ["seen_at"],
    }
    column = next(c for c in inspector.get_columns("sightings") if c["name"] == "evidence_path")
    assert column["nullable"] and column["type"].length == 500
    with eng.connect() as connection:
        version = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        assert version == "0002_sighting_evidence"


def _seed(eng):
    with Session(eng) as session:
        room = Room(name="Çalışma odası")
        item = Item(name="Kitabım", detector_prompt="book", aliases=["Roman"])
        stack = Stack(name="Okunacaklar")
        session.add_all([room, item, stack])
        session.flush()

        desk = Anchor(room_id=room.id, name="Masa", detector_prompt="desk", embedding=[0.25] * EMBED_DIM)
        reference = ItemReference(item_id=item.id, image_path="kitap.jpg", embedding=[0.5] * EMBED_DIM)
        member = StackMember(stack_id=stack.id, item_id=item.id, position=1)
        photo = Observation(room_id=room.id, source=ObservationSource.photo, image_path="oda.jpg", status="done")
        session.add_all([desk, reference, member, photo])
        session.flush()

        session.add(Sighting(
            item_id=item.id, observation_id=photo.id, anchor_id=desk.id, stack_id=stack.id,
            relation=Relation.on, detail={"stack_position": 1}, bbox=[1, 2, 3, 4], confidence=0.95,
        ))
        session.commit()


def _snapshot(eng):
    # JSON ve vektörler dahil tüm sütunları SQLite'ta saklandığı biçimde karşılaştır.
    with eng.connect() as connection:
        return {
            name: connection.exec_driver_sql(f"SELECT * FROM {name} ORDER BY rowid").all()
            for name in TABLES
        }


def test_init_empty_database(eng):
    handlers = list(logging.getLogger().handlers)
    init_db(eng)
    assert logging.getLogger().handlers == handlers
    _assert_schema(eng)
    _seed(eng)
    with Session(eng) as session:
        sighting = session.scalars(select(Sighting)).one()
        assert sighting.relation == Relation.on
        assert sighting.anchor.room.name == "Çalışma odası"
        assert sighting.item.references[0].embedding[0] == 0.5
        assert sighting.stack.members[0].item == sighting.item


def test_init_stamps_legacy_database_without_data_loss(eng):
    Base.metadata.create_all(eng)
    _seed(eng)
    # Güncel ORM ile doldurduktan sonra eski create_all şemasına dön.
    with eng.begin() as connection:
        connection.exec_driver_sql("ALTER TABLE sightings DROP COLUMN evidence_path")
    assert "alembic_version" not in inspect(eng).get_table_names()
    assert "evidence_path" not in {c["name"] for c in inspect(eng).get_columns("sightings")}
    before = _snapshot(eng)
    assert all(before.values())

    init_db(eng)

    _assert_schema(eng)
    before["sightings"] = [(*row, None) for row in before["sightings"]]
    assert _snapshot(eng) == before


def test_init_is_idempotent(eng):
    init_db(eng)
    _seed(eng)
    before = _snapshot(eng)
    init_db(eng)
    _assert_schema(eng)
    assert _snapshot(eng) == before


def test_upgrade_downgrade_upgrade(eng):
    cfg = alembic_config()
    with eng.begin() as connection:
        cfg.attributes["connection"] = connection
        command.upgrade(cfg, "head")
        assert set(inspect(connection).get_table_names()) == TABLES | {"alembic_version"}
        command.downgrade(cfg, "0001_initial")
        assert "evidence_path" not in {c["name"] for c in inspect(connection).get_columns("sightings")}
        command.downgrade(cfg, "base")
        assert set(inspect(connection).get_table_names()) <= {"alembic_version"}
        command.upgrade(cfg, "head")
    _assert_schema(eng)


def test_postgresql_sql_without_live_database():
    cfg = alembic_config("postgresql+psycopg://")
    cfg.output_buffer = StringIO()
    command.upgrade(cfg, "head", sql=True)
    command.downgrade(cfg, "head:base", sql=True)
    sql = cfg.output_buffer.getvalue()
    assert "CREATE EXTENSION IF NOT EXISTS vector" in sql
    assert "ALTER TABLE sightings ADD COLUMN evidence_path VARCHAR(500)" in sql
    assert "ALTER TABLE sightings DROP COLUMN evidence_path" in sql
    assert sql.count(f"VECTOR({EMBED_DIM})") == 2
    for name, enum in [("observationsource", ObservationSource), ("relation", Relation)]:
        labels = ", ".join(f"'{member.name}'" for member in enum)
        assert f"CREATE TYPE {name} AS ENUM ({labels})" in sql
        assert f"DROP TYPE {name}" in sql


def test_ini_contains_no_database_credentials():
    cfg = alembic_config()
    contents = Path(cfg.config_file_name).read_text(encoding="utf-8").lower()
    assert cfg.get_main_option("sqlalchemy.url") == ""
    assert "://" not in contents
    assert "password" not in contents

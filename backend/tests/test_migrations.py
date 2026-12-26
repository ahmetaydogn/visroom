"""Boş kurulum ve eski create_all veritabanından kayıpsız geçiş."""

import logging
import re
from io import StringIO
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest
from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import JSON, create_engine, event, inspect, select, text
from sqlalchemy.orm import Session

from app import db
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
FK_INDEXES = {
    "ix_sightings_observation_id": ("sightings", "observation_id"),
    "ix_item_references_item_id": ("item_references", "item_id"),
    "ix_anchors_room_id": ("anchors", "room_id"),
}
INDEXES = {
    **FK_INDEXES, "ix_sightings_item_id": ("sightings", "item_id"), "ix_sightings_seen_at": ("sightings", "seen_at"),
}


@pytest.fixture
def eng():
    engine = create_engine("sqlite://")
    try:
        yield engine
    finally:
        engine.dispose()


def _indexes(bind):
    inspector = inspect(bind)
    return {i["name"]: (table, *i["column_names"]) for table in TABLES for i in inspector.get_indexes(table)}


def _assert_schema(eng):
    inspector = inspect(eng)
    assert set(inspector.get_table_names()) == TABLES | {"alembic_version"}
    assert _indexes(eng) == INDEXES
    column = next(c for c in inspector.get_columns("sightings") if c["name"] == "evidence_path")
    assert column["nullable"] and column["type"].length == 500
    bbox = next(c for c in inspector.get_columns("item_references") if c["name"] == "bbox")
    assert bbox["nullable"] and isinstance(bbox["type"], JSON)
    books = next(c for c in inspector.get_columns("observations") if c["name"] == "book_candidates")
    assert books["nullable"] and isinstance(books["type"], JSON)
    local = [c for c in inspector.get_columns("observations") if c["name"] in ("local_fallback", "large_local_model")]
    assert len(local) == 2 and not any(c["nullable"] for c in local)
    anchor_image = next(c for c in inspector.get_columns("anchors") if c["name"] == "image_path")
    assert anchor_image["nullable"] and anchor_image["type"].length == 500
    anchor_bbox = next(c for c in inspector.get_columns("anchors") if c["name"] == "bbox")
    assert anchor_bbox["nullable"] and isinstance(anchor_bbox["type"], JSON)
    with eng.connect() as connection:
        version = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
        assert version == "0008_local_fallback"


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
        connection.exec_driver_sql("ALTER TABLE item_references DROP COLUMN bbox")
        connection.exec_driver_sql("ALTER TABLE observations DROP COLUMN book_candidates")
        connection.exec_driver_sql("ALTER TABLE observations DROP COLUMN status_at")
        connection.exec_driver_sql("ALTER TABLE observations DROP COLUMN local_fallback")
        connection.exec_driver_sql("ALTER TABLE observations DROP COLUMN large_local_model")
        connection.exec_driver_sql("ALTER TABLE anchors DROP COLUMN image_path")
        connection.exec_driver_sql("ALTER TABLE anchors DROP COLUMN bbox")
        for name in FK_INDEXES:
            connection.exec_driver_sql(f"DROP INDEX {name}")
    assert "alembic_version" not in inspect(eng).get_table_names()
    assert "evidence_path" not in {c["name"] for c in inspect(eng).get_columns("sightings")}
    before = _snapshot(eng)
    assert all(before.values())

    init_db(eng)

    _assert_schema(eng)
    before["sightings"] = [(*row, None) for row in before["sightings"]]
    before["item_references"] = [(*row, None) for row in before["item_references"]]
    before["observations"] = [(*row, None, None, 0, 0) for row in before["observations"]]
    before["anchors"] = [(*row, None, None) for row in before["anchors"]]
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
        command.downgrade(cfg, "0007_anchor_photo")
        assert not {"local_fallback", "large_local_model"} & {c["name"] for c in inspect(connection).get_columns("observations")}
        command.downgrade(cfg, "0006_status_at")
        assert not {"image_path", "bbox"} & {c["name"] for c in inspect(connection).get_columns("anchors")}
        assert "status_at" in {c["name"] for c in inspect(connection).get_columns("observations")}
        command.downgrade(cfg, "0004_reference_bbox")
        assert "book_candidates" not in {c["name"] for c in inspect(connection).get_columns("observations")}
        assert "bbox" in {c["name"] for c in inspect(connection).get_columns("item_references")}
        command.downgrade(cfg, "0003_fk_indexes")
        assert _indexes(connection) == INDEXES
        assert "bbox" not in {c["name"] for c in inspect(connection).get_columns("item_references")}
        command.downgrade(cfg, "0002_sighting_evidence")
        assert _indexes(connection) == {name: INDEXES[name] for name in INDEXES.keys() - FK_INDEXES.keys()}
        assert "evidence_path" in {c["name"] for c in inspect(connection).get_columns("sightings")}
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
    assert "ALTER TABLE item_references ADD COLUMN bbox JSON" in sql
    assert "ALTER TABLE item_references DROP COLUMN bbox" in sql
    assert "ALTER TABLE observations ADD COLUMN book_candidates JSON" in sql
    assert "ALTER TABLE observations DROP COLUMN book_candidates" in sql
    assert "ALTER TABLE observations ADD COLUMN status_at TIMESTAMP WITH TIME ZONE" in sql
    assert "ALTER TABLE observations DROP COLUMN status_at" in sql
    assert "ALTER TABLE anchors ADD COLUMN image_path VARCHAR(500)" in sql
    assert "ALTER TABLE anchors ADD COLUMN bbox JSON" in sql
    assert "ALTER TABLE anchors DROP COLUMN bbox" in sql
    assert "ALTER TABLE anchors DROP COLUMN image_path" in sql
    assert sql.count("VECTOR(384)") == 2
    for name, (table, column) in FK_INDEXES.items():
        assert f"CREATE INDEX {name} ON {table} ({column})" in sql and f"DROP INDEX {name}" in sql
    for name, enum in [("observationsource", ObservationSource), ("relation", Relation)]:
        labels = ", ".join(f"'{member.name}'" for member in enum)
        assert f"CREATE TYPE {name} AS ENUM ({labels})" in sql
        assert f"DROP TYPE {name}" in sql


def test_initial_revision_does_not_depend_on_settings():
    """Ayarlardaki embed_dim veya modeller değişse de ilk göçün şeması aynı kalmalı."""
    revision = ScriptDirectory.from_config(alembic_config()).get_revision("0001_initial")
    assert revision.module.INITIAL_EMBED_DIM == 384
    assert re.search(r"^(from|import) app\b", Path(revision.path).read_text(encoding="utf-8"), re.MULTILINE) is None


def test_migrated_schema_matches_models(eng):
    """Göçlerin kurduğu şema ile modeller arasında tablo, sütun veya indeks farkı kalmamalı."""
    init_db(eng)
    with eng.connect() as connection:
        # SQLite vektör sütununu kendi türüyle geri okuyamaz, türler karşılaştırılmaz.
        assert compare_metadata(MigrationContext.configure(connection, opts={"compare_type": False}), Base.metadata) == []


@pytest.mark.parametrize("legacy", [False, True])
def test_init_runs_in_one_transaction(eng, monkeypatch, legacy):
    """Danışma kilidi işlem boyunca tutulur. stamp veya upgrade kendi commit'ini yapsaydı kilit erken düşerdi."""
    if legacy:
        with eng.begin() as connection:
            cfg = alembic_config()
            cfg.attributes["connection"] = connection
            command.upgrade(cfg, "0001_initial")
            connection.exec_driver_sql("DROP TABLE alembic_version")
    events = []
    event.listen(eng, "commit", lambda connection: events.append("commit"))
    event.listen(eng, "rollback", lambda connection: events.append("rollback"))
    for name in ("stamp", "upgrade"):
        def spy(cfg, revision, run=getattr(command, name), name=name):
            run(cfg, revision)
            assert cfg.attributes["connection"].in_transaction()
            events.append(name)

        monkeypatch.setattr(db.command, name, spy)
    init_db(eng)
    assert events == [*(["stamp"] if legacy else []), "upgrade", "commit"]
    _assert_schema(eng)


@pytest.mark.parametrize("dialect", ["postgresql", "sqlite"])
def test_init_takes_advisory_lock_first_on_postgresql(monkeypatch, dialect):
    calls, engine = [], MagicMock()
    connection = engine.begin.return_value.__enter__.return_value
    connection.dialect.name = dialect
    connection.execute.side_effect = lambda statement, params=None: calls.append((str(statement), params))
    engine.begin.return_value.__exit__.side_effect = lambda *exc: calls.append("commit")

    def tables(_connection):
        calls.append("inspect")
        return Mock(get_table_names=lambda: ["rooms"])

    monkeypatch.setattr(db, "inspect", tables)
    monkeypatch.setattr(db.command, "stamp", lambda cfg, revision: calls.append(("stamp", revision)))
    monkeypatch.setattr(db.command, "upgrade", lambda cfg, revision: calls.append(("upgrade", revision)))
    init_db(engine)
    locked = [
        ("SELECT pg_advisory_xact_lock(:key)", {"key": db.MIGRATION_LOCK_KEY}),
        ("CREATE EXTENSION IF NOT EXISTS vector", None),
    ]
    assert calls == [
        *(locked if dialect == "postgresql" else []),
        "inspect", ("stamp", "0001_initial"), ("upgrade", "head"), "commit",
    ]
    assert 0 < db.MIGRATION_LOCK_KEY < 2**63  # PostgreSQL bigint


def test_ini_contains_no_database_credentials():
    cfg = alembic_config()
    contents = Path(cfg.config_file_name).read_text(encoding="utf-8").lower()
    assert cfg.get_main_option("sqlalchemy.url") == ""
    assert "://" not in contents
    assert "password" not in contents

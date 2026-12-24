"""Raf listesinin okunması, toplu onayı ve kayıtların yaşam döngüsü."""

import warnings
from datetime import datetime

import pytest
from sqlalchemy import event, select
from sqlalchemy.dialects import postgresql

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from app.db import get_session
from app.main import app
from app.models import Anchor, Item, Observation, ObservationSource, Relation, Room, Sighting

PATH = "/observations/8/books"
NOW = datetime(2026, 1, 5, 10, 20, 30)


def candidate(key, title, aid=4, level=2):
    return dict(key=key, title=title, author="Yazar", sure=True, readable=True, anchor_id=aid, shelf_level=level,
                bbox=[10, 11, 92, 45] if aid else None, confidence=0.86, seen_at=NOW.isoformat())


@pytest.fixture
def client(db_session, monkeypatch):
    db_session.add(Room(id=1, name="Salon"))
    db_session.flush()
    db_session.add(Anchor(id=4, name="Kitaplık", detector_prompt="bookshelf", room_id=1, shelf_levels=3))
    db_session.add(Observation(id=8, room_id=1, source=ObservationSource.video, status="done", book_candidates=[
        candidate("a", "Dune"), candidate("b", "Dune Sapkınları", level=None),
        candidate("c", "HOBBIT"), candidate("d", "İnce Memed", None, None),
    ]))
    db_session.commit()
    monkeypatch.setitem(app.dependency_overrides, get_session, lambda: db_session)
    return TestClient(app)


def body(*pairs):
    return {"books": [{"key": key, "name": name} for key, name in pairs]}


def test_get_excludes_exact_names_and_aliases_only(client, db_session):
    db_session.add_all([
        Item(name="DÛNE", detector_prompt="book", aliases=["Hobbit"]),
        Item(name="Başka", detector_prompt="box", aliases=["ince memed"]),
    ])
    db_session.commit()
    assert client.get(PATH).json() == [dict(candidate("b", "Dune Sapkınları", level=None), anchor_name="Kitaplık")]
    assert "book_candidates" not in client.get("/observations/8").json()
    assert client.get("/observations/999/books").status_code == 404
    assert client.post("/observations/999/books", json=body(("a", "Dune"))).status_code == 404


def test_legacy_and_empty_observations(client, db_session):
    for empty in (None, []):
        db_session.get(Observation, 8).book_candidates = empty
        db_session.commit()
        assert client.get(PATH).json() == []
        assert client.post(PATH, json=body(("a", "Dune"))).status_code == 422


def test_accepts_200_but_rejects_201_valid_selections(client, db_session):
    books = [candidate(str(i), f"Başlık {i}") for i in range(201)]
    db_session.get(Observation, 8).book_candidates = books
    db_session.commit()
    choices = [(row["key"], row["title"]) for row in books]
    assert client.post(PATH, json=body(*choices)).status_code == 422
    assert db_session.query(Item).count() == 0
    assert len(client.post(PATH, json=body(*choices[:200])).json()["added"]) == 200
    assert db_session.query(Sighting).count() == 200
    assert [row["key"] for row in client.get(PATH).json()] == ["200"]


def test_post_locks_once_saves_locations_and_rejects_replay_with_edited_names(client, db_session):
    commits, statements = [], []

    @event.listens_for(db_session, "after_commit")
    def record_commit(session):
        commits.append(True)

    @event.listens_for(db_session, "do_orm_execute")
    def record_lock(ctx):
        if ctx.is_select:
            statements.append(str(ctx.statement.compile(dialect=postgresql.dialect())))

    request = body(("a", "  Dune I  "), ("b", "Dune Sapkınları"), ("d", "İnce Memed"))
    response = client.post(PATH, json=request)
    assert response.status_code == 200 and len(commits) == 1
    assert "FROM observations" in statements[0] and "FOR UPDATE" in statements[0]
    data = response.json()
    assert data["skipped"] == [] and data["unlocated"] == 1
    assert [it["name"] for it in data["added"]] == ["Dune I", "Dune Sapkınları", "İnce Memed"]
    assert all(it["detector_prompt"] == "book" and it["aliases"] == [] for it in data["added"])
    assert [r["key"] for r in client.get(PATH).json()] == ["c"]
    db_session.expire_all()
    rows = db_session.scalars(select(Sighting).order_by(Sighting.id)).all()
    assert [r.item_id for r in rows] == [it["id"] for it in data["added"][:2]]
    assert [r.detail for r in rows] == [{"source": "vlm_spine", "shelf_level": 2}, {"source": "vlm_spine"}]
    for row in rows:
        assert (row.observation_id, row.relation, row.anchor_id) == (8, Relation.inside, 4)
        assert row.bbox == [10, 11, 92, 45] and row.seen_at == NOW and row.confidence == 0.86
    assert len(client.get("/observations/8/sightings").json()) == 2
    assert client.post(PATH, json=request).json() == {
        "added": [], "skipped": ["Dune I", "Dune Sapkınları", "İnce Memed"], "unlocated": 0,
    }
    assert client.post(PATH, json=body(("a", "Yeni ad"))).json()["skipped"] == ["Yeni ad"]
    assert db_session.query(Item).count() == 3 and db_session.query(Sighting).count() == 2


def test_post_skips_raced_titles_aliases_and_duplicate_new_names(client, db_session):
    assert len(client.get(PATH).json()) == 4
    db_session.add(Item(name="Hobbit", detector_prompt="book", aliases=["DÛNE"]))
    db_session.commit()
    response = client.post(PATH, json=body(("c", "Hobbit I"), ("a", "Dune"), ("b", "Şehir"), ("d", "SEHIR")))
    assert response.json()["skipped"] == ["Hobbit I", "Dune", "SEHIR"]
    added, = response.json()["added"]
    assert added["name"] == "Şehir"
    assert db_session.query(Sighting).one().item_id == added["id"]


def test_deleted_anchor_does_not_create_location(client, db_session):
    assert client.delete("/anchors/4").status_code == 200
    row = client.get(PATH).json()[0]
    assert row["anchor_id"] is row["anchor_name"] is row["shelf_level"] is row["bbox"] is None
    result = client.post(PATH, json=body(("a", "Dune"))).json()
    assert result["unlocated"] == 1 and result["added"][0]["name"] == "Dune"
    assert db_session.query(Sighting).count() == 0


@pytest.mark.parametrize("request_body", [
    body(), body(("a", "Dune"), ("x", "Bilinmeyen")), body(("a", "Dune"), ("a", "Dune II")),
    body(("a", "  ")), body(("a", "x" * 201)), body(("a", "İki\nsatır")),
    {"books": [{"key": "a", "name": "Dune", "anchor_id": 5}]},
])
def test_invalid_request_is_atomic(client, db_session, request_body):
    assert client.post(PATH, json=request_body).status_code == 422
    assert db_session.query(Item).count() == db_session.query(Sighting).count() == 0
    assert len(client.get(PATH).json()) == 4


@pytest.mark.parametrize("status", ["queued", "processing", "failed"])
def test_unfinished_observation_rejected(client, db_session, status):
    db_session.get(Observation, 8).status = status
    db_session.commit()
    assert client.post(PATH, json=body(("a", "Dune"))).status_code == 409
    assert db_session.query(Item).count() == 0


@pytest.mark.parametrize("path", ["/observations/8", "/rooms/1"])
def test_delete_scan_or_room_keeps_books_and_removes_candidates_and_sightings(client, db_session, path):
    assert client.post(PATH, json=body(("a", "Dune"), ("d", "İnce Memed"))).status_code == 200
    blocked = client.delete(path)
    assert blocked.status_code == 409 and blocked.json()["detail"]["counts"]["sightings"] == 1
    assert client.delete(path + "?cascade=true").status_code == 200
    assert client.get(PATH).status_code == 404
    assert db_session.query(Observation).count() == db_session.query(Sighting).count() == 0
    assert db_session.query(Item).count() == 2

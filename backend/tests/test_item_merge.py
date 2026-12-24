"""Eşya birleştirme, tek işlem ve commit sonrası medya temizliği."""

import warnings
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
from sqlalchemy import event, select
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError, OperationalError

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Using .httpx. with .starlette.testclient.")
    from fastapi.testclient import TestClient

from app import main
from app.config import get_settings
from app.db import get_session
from app.models import (
    EMBED_DIM, Item, ItemReference, Observation, ObservationSource, Sighting, Stack, StackMember, utcnow,
)


@pytest.fixture
def client(db_session, monkeypatch):
    db = db_session
    db.add_all([
        Item(id=1, name="Farem", detector_prompt="computer mouse", aliases=["Siyah fare", "SİYAH  FARE"]),
        Item(id=2, name="Fare", detector_prompt="mouse", aliases=["Siyah Fare", "FARE", "Farem", "Eski", "!!!"]),
        Item(id=3, name="Kitap", detector_prompt="books"),
    ])
    db.commit()
    monkeypatch.setitem(main.app.dependency_overrides, get_session, lambda: db)
    monkeypatch.setattr(main.jobs, "enqueue_reference", Mock(side_effect=AssertionError("Gömme işi açıldı")))
    return TestClient(main.app)


def media(name, data):
    path = Path(get_settings().media_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return str(path)


@pytest.fixture
def records(client, db_session):
    db = db_session
    shared = media("references/ortak.jpg", b"a")
    db.add_all([
        ItemReference(id=1, item_id=1, image_path=shared),
        ItemReference(id=2, item_id=2, image_path=media("references/eski.jpg", b"a")),
        ItemReference(id=3, item_id=2, image_path=media("references/net.jpg", b"a"),
                      embedding=[.3] * EMBED_DIM, bbox=[1, 2, 3, 4]),
        ItemReference(id=4, item_id=2, image_path=media("references/diger.jpg", b"b"), embedding=[.4] * EMBED_DIM),
        ItemReference(id=5, item_id=3, image_path=shared),
        ItemReference(id=6, item_id=1, image_path=media("references/hedef.jpg", b"c")),
    ])
    for i in range(1, 6):
        db.add(Observation(id=i, status="done", source=ObservationSource.video))
    db.flush()
    for i, (obs, owner, score) in enumerate([
        (1, 1, .3), (1, 2, .9), (2, 2, .2), (2, 1, .8), (3, 2, .5), (3, 1, .5),
        (4, 2, .7), (5, 1, .7), (1, 3, .4),
    ], 1):
        path = media(f"evidence/{i}.jpg", bytes([i]))
        db.add(Sighting(id=i, item_id=owner, observation_id=obs, confidence=score, evidence_path=path,
                        detail={"video_frames": i}))
    db.get(Observation, 4).image_path = db.get(Sighting, 3).evidence_path
    db.commit()
    return Path(get_settings().media_dir)


def test_merge_locks_in_order_and_commits_once_before_cleanup(client, db_session, records, monkeypatch):
    db = db_session
    locks = []
    commits = []

    @event.listens_for(db, "do_orm_execute")
    def capture(execution):
        if execution.is_select:
            sql = str(execution.statement.compile(dialect=postgresql.dialect()))
            if "FOR UPDATE" in sql:
                locks.append(sql)

    @event.listens_for(db, "after_commit")
    def committed(session):
        assert (records / "references/eski.jpg").exists() and (records / "evidence/1.jpg").exists()
        commits.append(True)

    result = client.post("/items/2/merge", json={"into": 1})
    assert result.status_code == 200, result.text
    assert result.json() == {"id": 1, "name": "Farem", "detector_prompt": "computer mouse",
                             "aliases": ["Siyah fare", "Fare", "Eski"]}
    assert "items.id IN" in locks[0] and "ORDER BY items.id FOR UPDATE" in locks[0]
    assert commits == [True]
    db.expire_all()
    assert db.get(Item, 2) is None
    assert list(db.execute(select(Sighting.id, Sighting.item_id).order_by(Sighting.id))) == [
        (2, 1), (4, 1), (6, 1), (7, 1), (8, 1), (9, 3)]
    assert db.get(Sighting, 2).detail == {"video_frames": 2}
    assert {p.name for p in (records / "evidence").iterdir()} == {f"{i}.jpg" for i in (2, 3, 4, 6, 7, 8, 9)}
    assert {p.name for p in (records / "references").iterdir()} == {"net.jpg", "ortak.jpg", "diger.jpg", "hedef.jpg"}
    assert list(db.execute(select(ItemReference.id, ItemReference.item_id).order_by(ItemReference.id))) == [
        (3, 1), (4, 1), (5, 3), (6, 1)]
    assert db.get(ItemReference, 3).bbox == [1, 2, 3, 4]
    assert db.get(ItemReference, 3).embedding[0] == pytest.approx(.3)
    assert db.get(ItemReference, 4).embedding[0] == pytest.approx(.4)


def test_shared_and_separate_stacks(client, db_session):
    db = db_session
    db.get(Item, 1).detector_prompt = "book"
    db.get(Item, 2).detector_prompt = "printed book"
    db.add_all([Stack(id=i, name=str(i)) for i in range(1, 4)])
    db.flush()
    for stack_id, members in enumerate(((2, 3, 1), (3, 2), (1, 3)), 1):
        for pos, item_id in enumerate(members, 1):
            db.add(StackMember(stack_id=stack_id, item_id=item_id, position=pos))
    db.commit()
    assert client.post("/items/2/merge", json={"into": 1}).status_code == 200
    db.expire_all()
    stacks = client.get("/stacks").json()
    assert [[(m["item_id"], m["position"]) for m in s["members"]] for s in stacks] == [
        [(3, 1), (1, 2)], [(3, 1), (1, 2)], [(1, 1), (3, 2)]]


@pytest.mark.parametrize("source,body,status", [
    (1, {"into": 1}, 422), (1, {"into": 3}, 422), (3, {"into": 2}, 422),
    (1, {"into": 9}, 404), (8, {"into": 1}, 404), (1, {}, 422), (2, {"into": True}, 422),
    (2, {"into": 1, "name": "X"}, 422),
])
def test_invalid_merge(client, db_session, source, body, status):
    assert client.post(f"/items/{source}/merge", json=body).status_code == status
    assert db_session.query(Item).count() == 3


def test_book_prompt_and_stack_membership(client, db_session):
    db = db_session
    db.get(Item, 2).detector_prompt = "open notebook"
    db.add(Stack(id=1, name="Yığın"))
    db.flush()
    db.add(StackMember(item_id=1, stack_id=1, position=1))
    db.commit()
    assert client.post("/items/2/merge", json={"into": 3}).status_code == 422
    assert client.post("/items/1/merge", json={"into": 2}).status_code == 422
    assert client.post("/items/1/merge", json={"into": 3}).status_code == 200


@pytest.mark.parametrize("status", ["queued", "processing"])
def test_active_scan_guard_matches_deletion(client, db_session, status):
    obs = Observation(source=ObservationSource.photo, status=status)
    db_session.add(obs)
    db_session.commit()
    response = client.post("/items/1/merge", json={"into": 2})
    assert response.status_code == 409 and response.json()["detail"]["code"] == "scan_active"
    assert db_session.query(Item).count() == 3
    obs.status_at = obs.created_at = utcnow() - timedelta(hours=7)
    db_session.commit()
    assert client.post("/items/1/merge", json={"into": 2}).status_code == 200


@pytest.mark.parametrize("error", [IntegrityError, OperationalError])
def test_rollback_keeps_rows_and_all_files(client, db_session, records, monkeypatch, error):
    db = db_session
    original = {p: p.read_bytes() for p in records.rglob("*.jpg")}
    monkeypatch.setattr(db, "commit", Mock(side_effect=error("commit", {}, Exception())))
    if error is IntegrityError:
        assert client.post("/items/2/merge", json={"into": 1}).status_code == 409
    else:
        with pytest.raises(error):
            client.post("/items/2/merge", json={"into": 1})
    assert db.get(Item, 2).name == "Fare" and db.get(Item, 1).aliases == ["Siyah fare", "SİYAH  FARE"]
    assert db.query(Sighting).count() == 9 and db.query(ItemReference).count() == 6
    assert db.get(ItemReference, 3).item_id == db.get(Sighting, 2).item_id == 2
    assert {p: p.read_bytes() for p in records.rglob("*.jpg")} == original

"""A2 düzenleme ve silme uçları. Yabancı anahtarlar açık, kuyruk sahte, medya geçici dizinde."""

import warnings
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest
from redis.exceptions import RedisError
from sqlalchemy import null, select
from sqlalchemy.exc import IntegrityError

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from app import main, models
from app.config import get_settings
from app.db import Base, get_session
from app.models import (
    EMBED_DIM, Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting, Stack,
    StackMember,
)


@pytest.fixture
def enqueue(monkeypatch):
    queue = Mock()
    monkeypatch.setattr(main.jobs, "enqueue_references", queue)
    monkeypatch.setattr(main.jobs, "enqueue_reference", Mock(side_effect=AssertionError("tekil gömme işi açılmamalı")))
    return queue


@pytest.fixture
def client(db_session, monkeypatch, enqueue):
    monkeypatch.setitem(main.app.dependency_overrides, get_session, lambda: db_session)
    return TestClient(main.app)


@pytest.fixture
def catalog(db_session):
    """1. oda ile hem çapa hem gözlem üzerinden, tek taraftan ve hiç ilişkisi olmayan konumlar."""
    db = db_session
    files = {}

    def media(folder, name):
        path = Path(get_settings().media_dir) / folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(name.encode())
        files[name] = path
        return str(path)

    db.add_all([
        Room(id=1, name="salon"), Room(id=2, name="mutfak"),
        Item(id=1, name="İnce Memed", detector_prompt="book", aliases=["Memed"]),
        Item(id=2, name="Kürk Mantolu Madonna", detector_prompt="book"),
        Item(id=3, name="Devlet", detector_prompt="book"),
        Stack(id=1, name="üçlü"), Stack(id=2, name="tek"), Stack(id=3, name="diğer"),
    ])
    db.flush()
    db.add_all([
        Anchor(id=1, room_id=1, name="kitaplık", detector_prompt="shelf", shelf_levels=4),
        Anchor(id=2, room_id=2, name="masa", detector_prompt="desk"),
        Observation(id=1, room_id=1, status="done", source=ObservationSource.photo,
                    image_path=media("observations", "oda.jpg")),
        Observation(id=2, room_id=2, status="done", source=ObservationSource.video,
                    image_path=media("videos", "oda.mp4")),
    ])
    for ref_id, item_id in enumerate((1, 1, 2), 1):
        db.add(ItemReference(id=ref_id, item_id=item_id, image_path=media("references", f"r{ref_id}.jpg")))
    for stack_id, members in enumerate(((3, 1, 2), (1,), (2,)), 1):
        for position, item_id in enumerate(members, 1):
            db.add(StackMember(stack_id=stack_id, item_id=item_id, position=position))
    db.flush()
    for sid, item_id, obs_id, anchor_id, stack_id in (
        (1, 1, 1, 1, 1), (2, 2, 1, 2, 1), (3, 1, 2, 1, 2), (4, 3, 2, 2, 1), (5, 2, 1, None, None),
    ):
        db.add(Sighting(
            id=sid, item_id=item_id, observation_id=obs_id, anchor_id=anchor_id, stack_id=stack_id,
            relation=Relation.on if anchor_id else None, evidence_path=media("evidence", f"s{sid}.jpg"),
        ))
    db.commit()
    return files


def _snapshot(db, files):
    rows = {table.name: db.execute(select(table).order_by(*table.primary_key)).all()
            for table in Base.metadata.sorted_tables}
    return rows, {name: path.read_bytes() for name, path in files.items()}


def _ids(db, model):
    return set(db.scalars(select(model.id)))


def test_room_name_is_unique_and_conflict_rolls_back(client, catalog, db_session):
    assert client.patch("/rooms/1", json={"name": " mutfak "}).status_code == 409
    assert db_session.get(Room, 1).name == "salon"
    for name in ("salon", "çalışma odası"):
        assert client.patch("/rooms/1", json={"name": f" {name} "}).json() == {"id": 1, "name": name}


def test_partial_anchor_patch_and_explicit_null(client, catalog):
    url = "/anchors/1"
    result = client.patch(url, json={"name": " raf "}).json()
    assert result == {"id": 1, "room_id": 1, "name": "raf", "shelf_levels": 4, "detector_prompt": "shelf"}
    assert client.patch(url, json={"shelf_levels": None}).json() == {**result, "shelf_levels": None}
    changes = {"shelf_levels": 2, "detector_prompt": "bookshelf"}
    assert client.patch(url, json=changes).json() == {**result, **changes}


def test_item_aliases_and_unchanged_prompt(client, catalog, enqueue):
    item = client.patch("/items/1", json={"name": " Yeni kitap "}).json()
    assert item == {"id": 1, "name": "Yeni kitap", "aliases": ["Memed"], "detector_prompt": "book"}
    aliases = ["", "   ", "  İlk ", "ilk", "X", "X", "İlk"]
    assert client.patch("/items/1", json={"aliases": aliases, "detector_prompt": " book "}).json() == {
        **item, "aliases": ["İlk", "X"],
    }
    assert client.patch("/items/1", json={"aliases": []}).json() == {**item, "aliases": []}
    enqueue.assert_not_called()


@pytest.mark.parametrize("resource", ["rooms", "anchors", "items"])
def test_empty_body_null_name_and_unknown_fields(client, catalog, resource, db_session):
    before = _snapshot(db_session, catalog)
    url = f"/{resource}/1"
    assert client.patch(url).status_code == 422
    for body in ({}, {"name": None}, {"name": "  "}, {"name": "ad\n"}, {"name": "x", "id": 4}):
        assert client.patch(url, json=body).status_code == 422
    assert _snapshot(db_session, catalog) == before
    assert client.patch(f"/{resource}/99", json={"name": "yeni"}).status_code == 404


@pytest.mark.parametrize("resource,changes", [
    ("rooms", {"name": "x" * 121}), ("anchors", {"name": "x" * 121}), ("items", {"name": "x" * 201}),
    ("anchors", {"detector_prompt": None}), ("items", {"detector_prompt": None}),
    ("anchors", {"detector_prompt": " "}), ("items", {"detector_prompt": "a\nb"}),
    ("items", {"detector_prompt": "x" * 81}), ("anchors", {"shelf_levels": 0}),
    ("items", {"aliases": None}), ("items", {"aliases": "tek"}), ("items", {"aliases": ["iki\nsatır"]}),
    ("items", {"aliases": ["x" * 201]}), ("items", {"aliases": [1]}),
])
def test_patch_validation(client, catalog, resource, changes, enqueue):
    assert client.patch(f"/{resource}/1", json=changes).status_code == 422
    enqueue.assert_not_called()


def test_patch_schema_only_allows_null_for_shelf_levels(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    for model in ("AnchorPatch", "ItemPatch"):
        schema = schemas[model]
        assert schema["minProperties"] == 1
        for key in ("name", "detector_prompt"):
            assert schema["properties"][key]["type"] == "string"
    levels = schemas["AnchorPatch"]["properties"]["shelf_levels"]
    assert {"type": "null"} in levels["anyOf"]


@pytest.mark.parametrize("failure", [None, RedisError, OSError])
def test_prompt_change_enqueues_after_commit_and_keeps_old_embedding(
    client, catalog, db_session, enqueue, failure, caplog,
):
    db_session.get(ItemReference, 1).embedding = [0.5] * EMBED_DIM
    db_session.commit()

    def enqueue_after_commit(ref_ids):
        assert not db_session.in_transaction()
        assert ref_ids == [1, 2]
        if failure:
            raise failure("gizli bağlantı ayrıntısı")

    enqueue.side_effect = enqueue_after_commit
    assert client.patch("/items/3", json={"detector_prompt": "novel"}).status_code == 200
    enqueue.assert_not_called()

    response = client.patch("/items/1", json={"detector_prompt": " open book "})
    assert response.status_code == 200 and response.json()["detector_prompt"] == "open book"
    enqueue.assert_called_once_with([1, 2])
    db_session.expire_all()
    assert db_session.get(Item, 1).detector_prompt == "open book"
    assert list(db_session.get(ItemReference, 1).embedding) == [0.5] * EMBED_DIM
    assert db_session.get(ItemReference, 2).embedding is None
    if failure:
        assert failure.__name__ in caplog.text and "gizli" not in caplog.text
        assert caplog.text.count("yeniden gömme kuyruğuna eklenemedi") == 1
        assert "2 referans" in caplog.text


@pytest.mark.parametrize("resource,counts", [
    ("rooms", {"anchors": 1, "observations": 1, "sightings": 4}),
    ("anchors", {"sightings": 2}),
    ("observations", {"sightings": 3}),
    ("items", {"sightings": 2, "references": 2, "stacks": 2}),
])
def test_no_cascade_changes_nothing(client, db_session, catalog, resource, counts):
    before = _snapshot(db_session, catalog)
    response = client.delete(f"/{resource}/1")
    assert response.status_code == 409
    detail = response.json()["detail"]
    assert detail["code"] == "has_dependents" and detail["message"]
    assert detail["counts"] == counts
    assert _snapshot(db_session, catalog) == before


@pytest.mark.parametrize("resource,deleted_sightings,deleted_files", [
    ("rooms", {1, 2, 3, 5}, {"oda.jpg"}),
    ("anchors", {1, 3}, set()),
    ("items", {1, 3}, {"r1.jpg", "r2.jpg"}),
    ("observations", {1, 2, 5}, {"oda.jpg"}),
    ("stacks", set(), set()),
])
def test_delete_scope_and_single_commit(
    client, db_session, catalog, resource, deleted_sightings, deleted_files, monkeypatch,
):
    db = db_session
    commit = Mock(wraps=db.commit)
    monkeypatch.setattr(db, "commit", commit)
    url = f"/{resource}/1"
    response = client.delete(url if resource == "stacks" else url + "?cascade=true")
    assert response.status_code == 200 and response.json() == {"deleted": 1}
    commit.assert_called_once_with()
    db.expire_all()
    assert _ids(db, Room) == ({2} if resource == "rooms" else {1, 2})
    assert _ids(db, Anchor) == ({2} if resource in ("rooms", "anchors") else {1, 2})
    assert _ids(db, Observation) == ({2} if resource in ("rooms", "observations") else {1, 2})
    assert _ids(db, Sighting) == {1, 2, 3, 4, 5} - deleted_sightings
    assert _ids(db, Item) == ({2, 3} if resource == "items" else {1, 2, 3})
    assert _ids(db, ItemReference) == ({3} if resource == "items" else {1, 2, 3})
    expected_stacks = {1: [3, 1, 2], 2: [1], 3: [2]}
    if resource == "items":
        expected_stacks = {1: [3, 2], 3: [2]}
    if resource == "stacks":
        del expected_stacks[1]
        assert [db.get(Sighting, i).stack_id for i in range(1, 6)] == [None, None, 2, None, None]
    stacks = client.get("/stacks").json()
    assert {s["id"]: [(m["position"], m["item_id"]) for m in s["members"]] for s in stacks} == {
        sid: list(enumerate(members, 1)) for sid, members in expected_stacks.items()
    }
    assert {name for name, path in catalog.items() if not path.exists()} == (
        deleted_files | {f"s{i}.jpg" for i in deleted_sightings}
    )
    assert client.delete(url).status_code == 404


def test_delete_without_dependents_and_no_zero_counts(client, db_session):
    db_session.add_all([Room(id=1, name="oda"), Item(id=1, name="kitap", detector_prompt="book")])
    db_session.flush()
    db_session.add(Anchor(id=1, room_id=1, name="raf", detector_prompt="shelf"))
    db_session.commit()
    assert client.delete("/rooms/1").json()["detail"]["counts"] == {"anchors": 1}
    for resource in ("anchors", "rooms", "items"):
        assert client.delete(f"/{resource}/1").json() == {"deleted": 1}


@pytest.mark.parametrize("resource", ["rooms", "anchors", "items", "observations", "stacks"])
def test_integrity_error_rolls_back_and_keeps_files(client, catalog, db_session, resource, monkeypatch):
    before = _snapshot(db_session, catalog)
    error = IntegrityError("commit", {}, Exception("çakışma"))
    monkeypatch.setattr(db_session, "commit", Mock(side_effect=error))
    assert client.delete(f"/{resource}/1?cascade=true").status_code == 409
    assert _snapshot(db_session, catalog) == before


def test_failed_prompt_change_does_not_enqueue(client, catalog, db_session, monkeypatch, enqueue):
    error = IntegrityError("commit", {}, Exception("çakışma"))
    monkeypatch.setattr(db_session, "commit", Mock(side_effect=error))
    assert client.patch("/items/1", json={"detector_prompt": "open book"}).status_code == 409
    assert db_session.get(Item, 1).detector_prompt == "book"
    enqueue.assert_not_called()


@pytest.mark.parametrize("status", ["queued", "processing"])
def test_active_scan_blocks_catalog_but_only_its_own_observation(client, catalog, db_session, status):
    db_session.get(Observation, 2).status = status
    db_session.commit()
    before = _snapshot(db_session, catalog)
    for url in ("/rooms/1", "/anchors/1", "/items/1", "/stacks/1", "/observations/2"):
        for suffix in ("", "?cascade=true"):
            response = client.delete(url + suffix)
            assert response.status_code == 409 and response.json()["detail"]["code"] == "scan_active"
    assert _snapshot(db_session, catalog) == before
    assert client.delete("/observations/1?cascade=true").json() == {"deleted": 1}
    assert client.delete("/sightings/3").json() == {"deleted": 3}
    assert client.delete("/items/1/references/1").json() == {"deleted": 1}
    assert db_session.get(Observation, 2).status == status


def test_processing_stall_allows_five_minutes_after_job_timeout():
    assert main.jobs.OBSERVATION_JOB_TIMEOUT == 900
    assert models.STALL_AFTER["processing"] == timedelta(seconds=main.jobs.OBSERVATION_JOB_TIMEOUT + 300)


@pytest.mark.parametrize("status", ["queued", "processing", "done", "failed"])
@pytest.mark.parametrize("seconds", [-1, 0, 1])
@pytest.mark.parametrize("legacy", [True, False])
def test_stalled_boundary_in_detail_list_and_delete(client, db_session, status, seconds, legacy, monkeypatch):
    now = datetime(2026, 12, 10, 12, tzinfo=timezone.utc)
    monkeypatch.setattr(models, "utcnow", lambda: now)
    since = now - timedelta(minutes=20 if status == "processing" else 360, seconds=seconds)
    db_session.add(Observation(
        id=1, status=status, source=ObservationSource.photo, image_path="oda.jpg",
        created_at=since if legacy else now - timedelta(days=1), status_at=null() if legacy else since,
    ))
    db_session.add(Item(id=1, name="kalem", detector_prompt="pen"))
    db_session.commit()
    db_session.expire_all()
    active = status in {"queued", "processing"}
    for row in (client.get("/observations/1").json(), client.get("/observations").json()[0]):
        assert row["stalled"] is (active and seconds > 0)
        assert row["retryable"] is (status == "failed" or row["stalled"])
        assert row["status"] == status
    for url in ("/items/1", "/observations/1"):
        response = client.delete(url)
        if active and seconds <= 0:
            assert response.status_code == 409 and response.json()["detail"]["code"] == "scan_active"
        else:
            assert response.json() == {"deleted": 1}


def test_newer_stalled_scan_does_not_hide_older_active_scan(client, db_session):
    now = models.utcnow()
    db_session.add_all([
        Observation(id=1, status="processing", source=ObservationSource.video,
                    created_at=now - timedelta(hours=1), status_at=now - timedelta(hours=1)),
        Observation(id=2, status="queued", source=ObservationSource.photo,
                    created_at=now - timedelta(hours=2), status_at=now - timedelta(hours=2)),
        Stack(id=1, name="kitaplar"),
    ])
    db_session.commit()
    assert client.delete("/stacks/1").json()["detail"]["code"] == "scan_active"
    assert client.delete("/observations/1").json() == {"deleted": 1}
    assert db_session.get(Observation, 2).status == "queued"


def test_cascade_protects_shared_external_and_reference_files(client, catalog, db_session, tmp_path):
    outside = tmp_path / "özel.jpg"
    outside.write_bytes(b"ozel")
    # Kalan konum, silinecek gözlemin dosyasını farklı bir yolla kullanıyor.
    photo = catalog["oda.jpg"]
    db_session.get(Sighting, 4).evidence_path = str(photo.parent / ".." / "observations" / photo.name)
    db_session.get(Sighting, 1).evidence_path = str(outside)
    # Dizin koruması, referans satırı yokken de geçerli.
    protected = catalog["r1.jpg"].parent / "koru.jpg"
    protected.write_bytes(b"koru")
    db_session.get(Sighting, 2).evidence_path = str(protected)
    db_session.get(ItemReference, 3).image_path = str(catalog["s3.jpg"])
    db_session.commit()
    assert client.delete("/rooms/1?cascade=true").json() == {"deleted": 1}
    assert all(p.exists() for p in (photo, outside, protected, catalog["s3.jpg"]))
    assert not catalog["s5.jpg"].exists()


@pytest.mark.parametrize("url", ["/items/1/references/1", "/items/1?cascade=true"])
def test_shared_reference_kept_until_last_reference_removed(client, catalog, db_session, url):
    path = catalog["r1.jpg"]
    db_session.get(ItemReference, 3).image_path = str(path)
    db_session.commit()
    assert client.delete(url).json() == {"deleted": 1}
    assert path.exists()
    assert client.delete("/items/2/references/3").json() == {"deleted": 3}
    assert not path.exists()


def test_external_reference_and_video_are_not_removed(client, catalog, db_session, tmp_path):
    outside = tmp_path / "dışarıda.jpg"
    outside.write_bytes(b"x")
    db_session.get(ItemReference, 1).image_path = str(outside)
    db_session.get(Observation, 2).image_path = str(outside)
    db_session.commit()
    assert client.delete("/items/1/references/1").json() == {"deleted": 1}
    assert client.delete("/observations/2?cascade=true").json() == {"deleted": 2}
    assert outside.read_bytes() == b"x"


def test_observation_without_sightings_removes_own_video(client, db_session):
    path = Path(get_settings().media_dir) / "videos" / "oda.mp4"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"video")
    db_session.add(Observation(id=7, source=ObservationSource.video, status="failed", image_path=str(path)))
    db_session.commit()
    assert client.delete("/observations/7").json() == {"deleted": 7}
    assert not path.exists()


def test_unlink_failure_is_logged_after_commit_and_other_files_are_removed(
    client, catalog, db_session, monkeypatch, caplog,
):
    locked = catalog["r1.jpg"]
    unlink = Path.unlink
    committed = False
    commit = db_session.commit

    def record_commit():
        nonlocal committed
        commit()
        committed = True

    def guarded(path, **kwargs):
        assert committed
        if path == locked:
            raise PermissionError(str(path))
        return unlink(path, **kwargs)

    monkeypatch.setattr(db_session, "commit", record_commit)
    monkeypatch.setattr(Path, "unlink", guarded)
    assert client.delete("/items/1?cascade=true").json() == {"deleted": 1}
    assert db_session.get(Item, 1) is None
    assert locked.exists() and not catalog["r2.jpg"].exists()
    assert "PermissionError" in caplog.text and locked.name not in caplog.text


@pytest.mark.parametrize("headers", [{"Origin": "https://yabanci.example"}, {"Sec-Fetch-Site": "cross-site"}])
def test_cross_site_writes_are_rejected(client, catalog, db_session, headers):
    before = _snapshot(db_session, catalog)
    for resource in ("rooms", "anchors", "items"):
        assert client.patch(f"/{resource}/1", json={"name": "yeni"}, headers=headers).status_code == 403
    for resource in ("rooms", "anchors", "items", "stacks", "observations"):
        assert client.delete(f"/{resource}/1?cascade=true", headers=headers).status_code == 403
    assert _snapshot(db_session, catalog) == before


def test_deleting_anchor_or_room_removes_only_unshared_anchor_photos(client, db_session, tmp_path):
    anchors_dir = Path(get_settings().media_dir) / "anchors"
    anchors_dir.mkdir(parents=True)
    own, room_photo, shared = [anchors_dir / f"a{i}.jpg" for i in range(3)]
    for path in (own, room_photo, shared):
        path.write_bytes(b"jpeg")
    outside = tmp_path / "disari.jpg"
    outside.write_bytes(b"jpeg")

    db_session.add_all([Room(id=1, name="oda"), Room(id=2, name="salon")])
    db_session.flush()
    db_session.add_all([
        Anchor(id=1, room_id=1, name="yatak", detector_prompt="bed", image_path=str(own), bbox=[1, 2, 3, 4]),
        Anchor(id=2, room_id=1, name="masa", detector_prompt="desk", image_path=str(room_photo)),
        Anchor(id=3, room_id=1, name="koltuk", detector_prompt="sofa", image_path=str(shared)),
        Anchor(id=4, room_id=2, name="koltuk", detector_prompt="sofa", image_path=str(shared)),
        Anchor(id=5, room_id=2, name="sehpa", detector_prompt="stool", image_path=str(outside)),
    ])
    db_session.commit()

    assert client.delete("/anchors/1").json() == {"deleted": 1}
    assert not own.exists() and room_photo.exists() and shared.exists()
    assert client.delete("/rooms/1?cascade=true").json() == {"deleted": 1}
    assert not room_photo.exists() and shared.exists()
    assert client.delete("/rooms/2?cascade=true").json() == {"deleted": 2}
    assert not shared.exists() and outside.exists()

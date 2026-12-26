"""Görev 1.3 (O3, D2): API doğrulamaları. Bellekte SQLite, Redis/GPU yok (iş kuyruğu sahte)."""

import warnings
from types import SimpleNamespace
from unittest import mock

import pytest
from sqlalchemy.exc import OperationalError

with warnings.catch_warnings():
    # Starlette, TestClient için httpx yerine httpx2 öneriyor; httpx ile sorunsuz çalışıyor. Yalnızca bu uyarı.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from app import main
from app.db import get_session
from app.models import Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting, Stack, StackMember


@pytest.fixture
def api(db_session, tmp_path, monkeypatch):
    enqueue = mock.Mock()
    monkeypatch.setattr(main.jobs, "enqueue_reference", enqueue)
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(media_dir=str(tmp_path)))
    main.app.dependency_overrides[get_session] = lambda: db_session
    try:
        # Bağlam yöneticisi olmadan: lifespan (PostgreSQL'e init_db) çalışmaz.
        yield TestClient(main.app), db_session, enqueue, tmp_path
    finally:
        main.app.dependency_overrides.clear()


def _room(client, name="oda"):
    r = client.post("/rooms", json={"name": name})
    assert r.status_code == 200
    return r.json()["id"]


def _anchor(client, room_id, name, prompt="desk"):
    return client.post(f"/rooms/{room_id}/anchors", json={"name": name, "detector_prompt": prompt}).json()["id"]


def _files():
    return {"image": ("termos.jpg", b"\xff\xd8\xff fake jpeg", "image/jpeg")}


def _photo_count(tmp_path):
    return len(list((tmp_path / "references").glob("*"))) if (tmp_path / "references").exists() else 0


# --- odalar ---

def test_duplicate_room_name_409(api):
    client, db, *_ = api
    _room(client, "salon")
    r = client.post("/rooms", json={"name": "salon"})
    assert r.status_code == 409
    assert db.query(Room).count() == 1
    assert client.post("/rooms", json={"name": "mutfak"}).status_code == 200  # oturum geri alındı, kullanılabilir


# --- elle konum ---

def test_manual_sighting_invalid_relation_422(api):
    client, db, *_ = api
    room = _room(client)
    item = Item(name="termos", detector_prompt="thermos", aliases=[])
    db.add(item)
    db.commit()
    r = client.post(f"/items/{item.id}/sightings", json={"room_id": room, "relation": "üstünde"})
    assert r.status_code == 422
    # Çapasız konum da kaydedilmez.
    r = client.post(f"/items/{item.id}/sightings", json={"room_id": room, "relation": "on"})
    assert r.status_code == 422 and "çapa" in r.json()["detail"] and "konum ilişkisi" in r.json()["detail"]
    assert db.query(Sighting).count() == 0
    desk = _anchor(client, room, "masa")
    r = client.post(f"/items/{item.id}/sightings", json={"room_id": room, "anchor_id": desk, "relation": "on"})
    assert r.status_code == 200 and r.json()["relation"] == "on" and r.json()["anchor_id"] == desk


def test_manual_sighting_unknown_room_404(api):
    client, db, *_ = api
    item = Item(name="termos", detector_prompt="thermos", aliases=[])
    db.add(item)
    db.commit()
    r = client.post(f"/items/{item.id}/sightings", json={"room_id": 999, "text": "masanın üstünde"})
    assert r.status_code == 404
    assert db.query(Sighting).count() == 0


@pytest.mark.parametrize("text", ["Koltuğun YANINDA, masanın önünde", "koltuğun yanında ve masanın"])
def test_manual_sighting_neighbors_case_insensitive(api, text):
    client, db, *_ = api
    room = _room(client)
    _anchor(client, room, "koltuk", "sofa")
    _anchor(client, room, "masa")
    item = Item(name="kumanda", detector_prompt="remote", aliases=[])
    db.add(item)
    db.commit()
    r = client.post(f"/items/{item.id}/sightings", json={"room_id": room, "text": text})
    assert r.status_code == 200
    sg = db.get(Sighting, r.json()["id"])
    assert sg.relation == Relation.next_to
    assert sg.detail.get("neighbors") == ["masa"]


def test_manual_sighting_yan_inside_word_is_not_neighbor(api):
    """'yan' bir kelimenin içinde geçiyorsa (Ayan) komşu listesi kurulmaz."""
    client, db, *_ = api
    room = _room(client)
    _anchor(client, room, "Ayan'ın masası")
    _anchor(client, room, "koltuk", "sofa")
    item = Item(name="kalem", detector_prompt="pen", aliases=[])
    db.add(item)
    db.commit()
    r = client.post(f"/items/{item.id}/sightings", json={"room_id": room, "text": "Ayan'ın masasının üstünde, koltuk"})
    assert r.status_code == 200
    assert "neighbors" not in db.get(Sighting, r.json()["id"]).detail


# --- eşya oluşturma: tek commit, sonra kuyruk ---

def test_create_item_unknown_room_leaves_nothing(api):
    client, db, enqueue, tmp_path = api
    r = client.post("/items", data={"name": "termos", "detector_prompt": "thermos", "room_id": 999,
                                     "where": "masanın üstünde"}, files=_files())
    assert r.status_code == 404
    db.rollback()
    assert db.query(Item).count() == 0 and db.query(ItemReference).count() == 0
    enqueue.assert_not_called()
    assert _photo_count(tmp_path) == 0


def test_create_item_success_enqueues_after_commit(api):
    client, db, enqueue, tmp_path = api
    room = _room(client)
    desk = _anchor(client, room, "çalışma masası")
    state = {}

    def check_committed(ref_id):  # kuyruğa atıldığı anda kayıt kalıcı olmalı
        state["in_tx"] = db.in_transaction()
        state["ref"] = db.get(ItemReference, ref_id)

    enqueue.side_effect = check_committed
    r = client.post("/items", data={"name": "termos", "detector_prompt": "thermos", "room_id": room,
                                     "where": "çalışma masamın üstünde"}, files=_files())
    assert r.status_code == 200
    enqueue.assert_called_once()
    assert state["ref"] is not None and state["in_tx"] is False
    sg = db.query(Sighting).one()
    assert (sg.anchor_id, sg.relation) == (desk, Relation.on)
    assert _photo_count(tmp_path) == 1


def test_create_item_commit_failure_no_enqueue_and_photo_removed(api, monkeypatch):
    client, db, enqueue, tmp_path = api
    monkeypatch.setattr(db, "commit", mock.Mock(side_effect=OperationalError("commit", {}, Exception("db yok"))))
    with pytest.raises(OperationalError):
        client.post("/items", data={"name": "termos", "detector_prompt": "thermos"}, files=_files())
    enqueue.assert_not_called()
    assert _photo_count(tmp_path) == 0


def test_create_item_bad_upload_leaves_nothing(api):
    client, db, enqueue, tmp_path = api
    room = _room(client)
    _anchor(client, room, "masa")
    r = client.post("/items", data={"name": "termos", "detector_prompt": "thermos", "room_id": room,
                                     "where": "masanın üstünde"},
                    files={"image": ("x.exe", b"MZ", "application/octet-stream")})
    assert r.status_code == 400
    db.rollback()
    assert db.query(Item).count() == 0 and db.query(Sighting).count() == 0
    enqueue.assert_not_called()


def test_create_item_unknown_anchor_leaves_nothing(api):
    client, db, enqueue, tmp_path = api
    room = _room(client)
    _anchor(client, room, "masa")
    r = client.post("/items", data={"name": "termos", "detector_prompt": "thermos", "room_id": room,
                                     "where": "kanepenin üstünde"}, files=_files())
    assert r.status_code == 422 and "çapa veya konum ilişkisi" in r.json()["detail"]
    db.rollback()
    assert db.query(Item).count() == db.query(Sighting).count() == db.query(ItemReference).count() == 0
    enqueue.assert_not_called()
    assert _photo_count(tmp_path) == 0


# --- kitap yığını ---

@pytest.mark.parametrize("titles", [["Suç ve Ceza", "Suç ve Ceza"], ["Suç ve Ceza", " suç ve ceza "]])
def test_stack_duplicate_titles_400(api, titles):
    client, db, *_ = api
    r = client.post("/stacks", json={"name": "yığın", "titles": titles})
    assert r.status_code == 400
    assert db.query(Stack).count() == 0


@pytest.mark.parametrize("titles", [["Oblomov", ""], ["Oblomov", "   "]])
def test_stack_empty_title_400(api, titles):
    client, db, *_ = api
    r = client.post("/stacks", json={"name": "yığın", "titles": titles})
    assert r.status_code == 400
    assert db.query(Stack).count() == 0 and db.query(Item).count() == 0


@pytest.mark.parametrize("titles", [["İnce Memed", "ince memed"], ["ISTANBUL", "ıstanbul"]])
def test_stack_duplicate_titles_turkish_case_400(api, titles):
    """casefold() 'İ'yi 'i̇' (noktalı) yapar ve 'ince'den ayırırdı; normalize Türkçe kurala göre birleştirir."""
    client, db, *_ = api
    r = client.post("/stacks", json={"name": "yığın", "titles": titles})
    assert r.status_code == 400
    assert db.query(Stack).count() == 0


def test_stack_unknown_room_404_leaves_nothing(api):
    client, db, *_ = api
    r = client.post("/stacks", json={"name": "yığın", "titles": ["A", "B"], "room_id": 999,
                                     "where": "kitaplığın en alt rafında"})
    assert r.status_code == 404
    db.rollback()
    assert db.query(Stack).count() == 0 and db.query(Item).count() == 0


def test_stack_ok_with_shelf(api):
    client, db, *_ = api
    room = _room(client)
    client.post(f"/rooms/{room}/anchors", json={"name": "kitaplık", "detector_prompt": "bookshelf", "shelf_levels": 4})
    r = client.post("/stacks", json={"name": "yığın", "titles": ["A", "B"], "room_id": room,
                                     "where": "kitaplığın en alt rafında"})
    assert r.status_code == 200 and len(r.json()["item_ids"]) == 2
    rows = db.query(Sighting).order_by(Sighting.id).all()
    assert [(s.relation, s.detail["shelf_level"], s.detail["stack_position"]) for s in rows] == [
        (Relation.inside, 1, 1), (Relation.inside, 1, 2)]


@pytest.mark.parametrize("where", ["masanın üstünde", "  masanın üstünde \n"])
def test_where_without_room_422_leaves_nothing(api, where):
    client, db, enqueue, tmp_path = api
    expected = {"code": "room_required", "field": "room_id", "message": "Konum cümlesi için oda seç."}
    r = client.post("/items", data={"name": "termos", "detector_prompt": "thermos", "where": where}, files=_files())
    assert r.status_code == 422 and r.json()["detail"] == expected
    r = client.post("/stacks", json={"name": "yığın", "titles": ["Oblomov", "Devlet"], "where": where})
    assert r.status_code == 422 and r.json()["detail"] == expected
    for table in (Item, ItemReference, Stack, StackMember, Observation, Sighting):
        assert db.query(table).count() == 0
    enqueue.assert_not_called()
    assert _photo_count(tmp_path) == 0


@pytest.mark.parametrize("where", ["   ", "\t\n ", None])
def test_whitespace_or_missing_where_is_ignored(api, where):
    client, db, *_ = api
    room = _room(client)
    for idx, room_id in enumerate((None, room)):
        item_data = {"name": f"termos-{idx}", "detector_prompt": "thermos"}
        stack_body = {"name": f"yığın-{idx}", "titles": [f"Kitap A{idx}", f"Kitap B{idx}"]}
        if room_id is not None:
            item_data["room_id"] = room_id
            stack_body["room_id"] = room_id
        if where is not None:
            item_data["where"] = where
            stack_body["where"] = where
        assert client.post("/items", data=item_data).status_code == 200
        assert client.post("/stacks", json=stack_body).status_code == 200
    assert db.query(Observation).count() == 0 and db.query(Sighting).count() == 0
    assert db.query(Stack).count() == 2 and db.query(Item).count() == 6


def test_three_book_stack_shares_single_observation(api):
    client, db, *_ = api
    room = _room(client)
    shelf = client.post(
        f"/rooms/{room}/anchors", json={"name": "kitaplık", "detector_prompt": "bookshelf", "shelf_levels": 4},
    ).json()["id"]
    r = client.post("/stacks", json={
        "name": "yığın", "titles": ["Oblomov", "Devlet", "Nutuk"],
        "room_id": room, "where": "kitaplığın en alt rafında",
    })
    assert r.status_code == 200
    payload = r.json()
    assert len(payload["item_ids"]) == 3
    obs = db.query(Observation).one()
    assert (obs.room_id, obs.source, obs.status) == (room, ObservationSource.manual, "done")
    rows = db.query(Sighting).order_by(Sighting.id).all()
    assert [s.item_id for s in rows] == payload["item_ids"]
    assert {(s.observation_id, s.anchor_id, s.stack_id) for s in rows} == {(obs.id, shelf, payload["id"])}
    assert [(s.relation, s.detail["shelf_level"], s.detail["stack_position"], s.detail["stack_size"]) for s in rows] == [
        (Relation.inside, 1, 1, 3), (Relation.inside, 1, 2, 3), (Relation.inside, 1, 3, 3),
    ]


def test_three_book_stack_bad_where_leaves_nothing(api):
    client, db, *_ = api
    room = _room(client)
    _anchor(client, room, "masa")
    r = client.post("/stacks", json={
        "name": "yığın", "titles": ["Oblomov", "Devlet", "Nutuk"],
        "room_id": room, "where": "kanepenin üstünde",
    })
    assert r.status_code == 422
    for table in (Stack, StackMember, Item, Observation, Sighting):
        assert db.query(table).count() == 0


# --- gözlem (fotoğraf) yükleme: commit hatasında dosya kalmaz ---

def test_upload_photo_commit_failure_no_enqueue_and_photo_removed(api, monkeypatch):
    client, db, _, tmp_path = api
    room = _room(client)
    enqueue = mock.Mock()
    monkeypatch.setattr(main.jobs, "enqueue_observation", enqueue)
    monkeypatch.setattr(db, "commit", mock.Mock(side_effect=OperationalError("commit", {}, Exception("db yok"))))
    with pytest.raises(OperationalError):
        client.post("/observations", data={"room_id": room}, files=_files())
    enqueue.assert_not_called()
    assert list((tmp_path / "observations").glob("*")) == []


@pytest.mark.parametrize("form, large", [({}, False), ({"large_model": "true"}, True), ({"large_model": "false"}, False)])
def test_upload_photo_success_keeps_photo_and_enqueues(api, monkeypatch, form, large):
    client, db, _, tmp_path = api
    room = _room(client)
    enqueue = mock.Mock()
    monkeypatch.setattr(main.jobs, "enqueue_observation", enqueue)
    r = client.post("/observations", data={"room_id": room, **form}, files=_files())
    assert r.status_code == 200 and r.json()["large_local_model"] is large
    enqueue.assert_called_once_with(r.json()["id"])
    assert len(list((tmp_path / "observations").glob("*"))) == 1


# --- D2: lifespan ---

def test_lifespan_runs_startup(monkeypatch, tmp_path):
    media = tmp_path / "media"
    init_db = mock.Mock()
    monkeypatch.setattr(main, "init_db", init_db)
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(media_dir=str(media)))
    with TestClient(main.app):
        init_db.assert_called_once()
        assert media.is_dir()

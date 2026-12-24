"""A5 ve A6. Gerçek sunucu, model veya medya dosyası kullanmadan çok odalı kayıt ve sorgular."""

import warnings
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image
from sqlalchemy import event

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from app import jobs, llm, main
from app.config import get_settings
from app.db import get_session
from app.models import Anchor, Item, Observation, ObservationSource, Relation, Room, Sighting, Stack, StackMember
from app.spatial import Box
from app.textmatch import room_mentions
from app.whereabouts import last_seen, latest_rooms, local_time
from app.worker import pipeline
from app.worker.vision import Detection

WHEN = datetime(2026, 1, 12, 11, 48, tzinfo=timezone.utc)


@pytest.fixture
def home(db_session):
    living, bedroom = Room(name="salon"), Room(name="yatak odası")
    rows = SimpleNamespace(
        living=living, bedroom=bedroom,
        table=Anchor(room=living, name="masa", detector_prompt="table"),
        desk=Anchor(room=bedroom, name="masa", detector_prompt="desk"),
        key=Item(name="anahtar", detector_prompt="key"),
        flask=Item(name="termos", detector_prompt="thermos"),
    )
    db_session.add_all(vars(rows).values())
    db_session.commit()
    return rows


@pytest.fixture
def api(db_session, monkeypatch):
    def session():
        try:
            yield db_session
        finally:
            db_session.rollback()  # Gerçek isteğin sonunda oturumun kapanması gibi.

    monkeypatch.setitem(main.app.dependency_overrides, get_session, session)
    monkeypatch.setattr(llm, "_generate", Mock(side_effect=AssertionError("Model çağrılmamalı")))
    return TestClient(main.app)


def _note(api, monkeypatch, text, room=None):
    monkeypatch.setattr(jobs, "run_transcription", Mock(return_value=text))
    return api.post("/voice/note", files={"audio": ("not.wav", b"ses", "audio/wav")},
                    data={"room_id": room.id} if room else {})


def _see(db, item, anchor, when=WHEN, relation=Relation.on):
    obs = Observation(room_id=anchor.room_id if anchor else None, source=ObservationSource.photo, status="done")
    db.add(obs)
    db.flush()
    row = Sighting(item_id=item.id, observation_id=obs.id, anchor_id=anchor.id if anchor else None,
                   seen_at=when, relation=relation, evidence_path="yerel.jpg")
    db.add(row)
    db.flush()
    return row


def _write_location(api, home, monkeypatch, path, text):
    room_id = home.bedroom.id
    if path == "manual":
        return api.post(f"/items/{home.key.id}/sightings", json={"room_id": room_id, "text": text})
    if path in ("voice", "voice_auto"):
        return _note(api, monkeypatch, "Anahtar " + text, home.bedroom if path == "voice" else None)
    if path == "stack":
        return api.post("/stacks", json={
            "name": "romanlar", "titles": ["Dune", "Oblomov"], "room_id": room_id, "where": text,
        })
    return api.post("/items", data={
        "name": "çanta", "detector_prompt": "bag", "room_id": room_id, "where": text,
    })


def _assert_no_writes(db_session):
    assert db_session.query(Item).count() == 2
    for table in (Observation, Sighting, Stack, StackMember):
        assert db_session.query(table).count() == 0


@pytest.mark.parametrize("path", ["manual", "voice", "stack", "item"])
def test_mismatch_rejects_entire_write(api, home, db_session, monkeypatch, path):
    response = _write_location(api, home, monkeypatch, path, "salondaki masanın üstünde")
    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "room_mismatch"
    assert (detail["spoken_room_id"], detail["selected_room_id"]) == (home.living.id, home.bedroom.id)
    assert "salon" in detail["message"] and "yatak odası" in detail["message"]
    _assert_no_writes(db_session)


def test_stack_failure_after_first_book_leaves_no_observation(api, home, db_session):
    """İlk kitap kendi adındaki oda sözcüğünü örter, ikinci kitapta oda çelişkisi çıkınca gözlem de geri alınır."""
    response = api.post("/stacks", json={
        "name": "romanlar",
        "titles": ["Yatak odası günlüğü", "Oblomov", "Nutuk"],
        "room_id": home.living.id,
        "where": "Yatak odası günlüğü masanın üstünde",
    })
    assert response.status_code == 422 and response.json()["detail"]["code"] == "room_mismatch"
    _assert_no_writes(db_session)


@pytest.mark.parametrize("path", ["manual", "voice", "voice_auto", "stack", "item"])
@pytest.mark.parametrize("text, names", [
    ("salondan aldım mutfaktaki masanın üstünde", "salon, mutfak"),
    ("yatak odasından aldım salondaki masanın üstünde", "yatak odası, salon"),
])
def test_multiple_rooms_reject_entire_write(api, home, db_session, monkeypatch, path, text, names):
    db_session.add(Anchor(room=Room(name="mutfak"), name="masa", detector_prompt="table"))
    db_session.commit()
    response = _write_location(api, home, monkeypatch, path, text)
    assert response.status_code == 422
    assert response.json()["detail"] == {
        "code": "multiple_rooms",
        "message": f"Cümlede birden çok oda geçiyor: {names}. Yalnızca eşyanın şimdi bulunduğu odayı yaz.",
    }
    _assert_no_writes(db_session)


@pytest.mark.parametrize("text", [
    "masanın üstünde", "Yatak odasındaki masanın üstünde", "Yatak odasında, yatak odasındaki masanın üstünde",
])
def test_manual_without_conflict(api, home, text):
    response = api.post(f"/items/{home.key.id}/sightings", json={"room_id": home.bedroom.id, "text": text})
    assert response.status_code == 200 and response.json()["anchor_id"] == home.desk.id


@pytest.mark.parametrize("text, name", [
    ("Yatağın üstünde", "yatak"), ("Salon sehpasının üstünde", "salon sehpası"),
    ("Yatak odasındaki salon sehpasının üstünde", "salon sehpası"),
])
def test_furniture_is_not_a_room(api, home, db_session, text, name):
    room = home.living if name == "yatak" else home.bedroom
    anchor = Anchor(room=room, name=name, detector_prompt="x")
    db_session.add(anchor)
    db_session.commit()
    response = api.post(f"/items/{home.key.id}/sightings", json={"room_id": room.id, "text": text})
    assert response.status_code == 200 and response.json()["anchor_id"] == anchor.id


def test_room_words_must_be_contiguous_and_outside_other_names():
    rooms = [(1, "yatak odası"), (2, "salon"), (3, "oda 1"), (4, "oda 2")]
    assert not room_mentions("Yatak ve çocuk odası", rooms)
    assert room_mentions("Oda 2'de masanın üzerinde", rooms) == {4: {0, 1}}
    assert room_mentions("Salon kumandası salondaki masada", rooms, ["salon kumandası"]) == {2: {2}}
    assert room_mentions("Salondaki masanın üstünde", rooms, ["salon masası"]) == {2: {0}}
    assert not room_mentions("Oda lambası masada", [(1, "oda")], ["oda lambası"])


@pytest.mark.parametrize("alias", [True, False])
def test_item_name_does_not_select_room(api, home, db_session, monkeypatch, alias):
    name = "yatak odası kumandası"
    remote = Item(name="kumanda" if alias else name, detector_prompt="remote", aliases=[name] if alias else [])
    db_session.add(remote)
    db_session.commit()
    text = "Yatak odası kumandası masanın üstünde"
    assert _note(api, monkeypatch, text).status_code == 422  # iki masa var
    response = _note(api, monkeypatch, text, home.living)
    assert response.status_code == 200 and response.json()["room_id"] == home.living.id
    answer = api.post("/ask", json={"question": "Yatak odası kumandası nerede?"}).json()
    assert answer["quick"] and answer["items"] == [remote.id] and "salonda" in answer["answer"]


def test_voice_infers_spoken_room_without_selection(api, home, monkeypatch):
    response = _note(api, monkeypatch, "Anahtar yatak odasındaki masanın üstünde")
    assert response.status_code == 200
    assert response.json()["anchor_id"] == home.desk.id


def test_voice_distinguishes_item_room_and_spoken_room(api, home, db_session, monkeypatch):
    remote = Item(name="yatak odası kumandası", detector_prompt="remote")
    db_session.add(remote)
    db_session.commit()
    text = "Yatak odası kumandası salondaki masanın üstünde"
    conflict = _note(api, monkeypatch, text, home.bedroom)
    assert conflict.status_code == 422 and conflict.json()["detail"]["spoken_room_id"] == home.living.id
    assert db_session.query(Observation).count() == 0
    saved = _note(api, monkeypatch, text, home.living).json()
    assert (saved["item_id"], saved["anchor_id"]) == (remote.id, home.table.id)
    assert db_session.query(Observation).count() == 1


def test_room_is_neither_neighbor_nor_second_item(api, home, db_session, monkeypatch):
    db_session.add_all([
        Anchor(room=home.bedroom, name="yatak", detector_prompt="bed"),
        Item(name="yatak", detector_prompt="bed"),
    ])
    db_session.commit()
    response = _note(api, monkeypatch, "Anahtar yatak odasındaki masanın yanında")
    assert response.status_code == 200
    data = response.json()
    assert data["item_id"] == home.key.id and data["anchor_id"] == home.desk.id and data["detail"] == {}


def test_quick_and_llm_facts_use_each_room(api, db_session, home, monkeypatch):
    _see(db_session, home.flask, home.table, WHEN - timedelta(days=1))
    _see(db_session, home.flask, home.desk)
    db_session.commit()
    question = {"question": "Termos nerede?"}
    data = api.post("/ask", json=question).json()
    assert data["quick"]
    assert data["answer"] == f"termos en son {local_time(WHEN)} yatak odasında görüldü: masa üstünde."
    assert data["facts"] == (
        f"- termos: en son {local_time(WHEN)} yatak odasında görüldü: masa üstünde.\n"
        "  En sık görüldüğü yerler: yatak odasında masa üstünde (1 kez); salonda masa üstünde (1 kez)"
    )
    generate = Mock(return_value="Yatak odasında.")
    monkeypatch.setattr(llm, "_generate", generate)
    api.post("/ask", json={**question, "use_llm": True})
    assert data["facts"] in generate.call_args.args[0][1]["content"]


@pytest.mark.parametrize("single", [True, False])
def test_one_room_and_uncertain_suffix(api, db_session, home, single):
    if single:
        db_session.delete(home.desk)
        db_session.flush()
        db_session.delete(home.bedroom)
    home.living.name = "Oda 2"
    _see(db_session, home.key, home.table)
    db_session.commit()
    data = api.post("/ask", json={"question": "Anahtar nerede?"}).json()
    room = "" if single else "(Oda 2) "
    assert data["answer"] == f"anahtar en son {local_time(WHEN)} {room}görüldü: masa üstünde."
    assert data["facts"] == (f"- anahtar: en son {local_time(WHEN)} {room}görüldü: masa üstünde.\n"
                             f"  En sık görüldüğü yerler: {room}masa üstünde (1 kez)")


def test_namesakes_group_contents_and_evidence(api, home, db_session):
    home.desk.name = " MASA "
    _see(db_session, home.flask, home.table, WHEN - timedelta(days=1))
    second = _see(db_session, home.flask, home.desk)
    first = _see(db_session, home.key, home.table)
    _see(db_session, home.key, home.desk, WHEN + timedelta(days=1), relation=None)
    db_session.commit()
    data = api.post("/ask", json={"question": "Masanın üstünde ne var?", "use_llm": True}).json()
    assert data["answer"] == "Salonda: anahtar. Yatak odasında: termos."
    assert not data["quick"] and data["items"] == [home.key.id, home.flask.id]
    assert [e["sighting_id"] for e in data["evidences"]] == [first.id, second.id]
    assert [e["room_name"] for e in data["evidences"]] == ["salon", "yatak odası"]


@pytest.mark.parametrize("room, expected", [("salondaki", "anahtar"), ("yatak odasındaki", "termos")])
def test_spoken_room_is_not_an_item_or_anchor(api, db_session, home, room, expected):
    db_session.add_all([
        Item(name="salon kumandası", detector_prompt="remote"),
        Item(name="yatak odası kumandası", detector_prompt="remote"),
        Anchor(room=home.bedroom, name="yatak", detector_prompt="bed"),
    ])
    _see(db_session, home.key, home.table)
    _see(db_session, home.flask, home.desk)
    db_session.commit()
    data = api.post("/ask", json={"question": f"{room} masanın üstünde ne var?"}).json()
    assert [e["item_name"] for e in data["evidences"]] == [expected]
    assert room.removesuffix("ki") in data["answer"].lower()


@pytest.mark.parametrize("same_room", [True, False])
def test_other_ambiguities_are_not_grouped(api, db_session, home, same_room):
    if same_room:
        home.desk.room = home.living
    else:
        home.desk.name = "çalışma masası"
        home.table.name = "yemek masası"
    _see(db_session, home.flask, home.desk)
    db_session.commit()
    data = api.post("/ask", json={"question": "Masanın üstünde ne var?"}).json()
    assert data["items"] == data["evidences"] == []


def _stack(db, name):
    stack = Stack(name=name)
    for i in range(1, 5):
        book = Item(name=f"{name} {i}", detector_prompt="book")
        stack.members.append(StackMember(item=book, position=i))
    db.add(stack)
    db.flush()
    return stack


@pytest.mark.parametrize("single, here, elsewhere, match", [
    (True, 0, 0, True), (False, 0, 0, False), (False, 0, 4, False), (False, 2, 2, False),
    (False, 2, 0, False), (False, 3, 1, True), (False, 3, 0, True), (False, 4, 0, True),
])
def test_counted_stack_needs_majority(db_session, caplog, single, here, elsewhere, match):
    shelf = Anchor(room=Room(name="salon"), name="raf", detector_prompt="shelf", shelf_levels=2)
    db_session.add(shelf)
    if not single:
        other = Anchor(room=Room(name="oda"), name="masa", detector_prompt="desk")
        db_session.add(other)
    stack = _stack(db_session, "romanlar")
    for i, member in enumerate(stack.members):
        if i < here + elsewhere:
            _see(db_session, member.item, shelf if i < here else other)
    obs = Observation(room_id=shelf.room_id, source=ObservationSource.video)
    db_session.add(obs)
    db_session.commit()
    settings = get_settings()
    catalog = pipeline._prepare_catalog(db_session, obs, settings, WHEN)
    image = Image.new("RGB", (160, 120))
    frame = pipeline._Frame.prepare(image, 640)
    frame.dets = [Detection("shelf", Box(0, 5, 150, 115), 0.9)] + [
        Detection("book", Box(10, y, 60, y + 10), 0.8) for y in range(60, 100, 10)
    ]
    pipeline._match_frame(Mock(), frame, catalog, obs, settings.match_threshold)
    if match:
        assert [s.item_id for s in frame.sightings] == [m.item_id for m in stack.members]
        assert all(s.stack_id == stack.id and s.anchor_id == shelf.id for s in frame.sightings)
    else:
        assert not frame.sightings and "çoğunluğu" in caplog.text
        assert [i for i, _ in pipeline._missing_books(frame, catalog)] == [m.item_id for m in stack.members]
        assert len(frame.book_boxes) == 4


def test_last_rooms_ignore_unknown_and_order_by_date_then_id(db_session, home):
    _see(db_session, home.key, home.table)
    _see(db_session, home.key, home.desk, WHEN - timedelta(days=1))
    _see(db_session, home.flask, home.table)
    _see(db_session, home.flask, home.desk)
    _see(db_session, home.flask, home.table, WHEN + timedelta(days=1), relation=None)
    _see(db_session, home.key, None, WHEN + timedelta(days=1))
    ids = [home.key.id, home.flask.id]
    rooms = latest_rooms(db_session, ids)
    assert rooms == {i: last_seen(db_session, i).room_id for i in ids}
    assert rooms == {home.key.id: home.living.id, home.flask.id: home.bedroom.id}


def test_catalog_queries_do_not_grow_per_member(db_session, home):
    obs = Observation(room_id=home.living.id, source=ObservationSource.photo)
    db_session.add(obs)
    _stack(db_session, "ilk")
    db_session.commit()

    def query_count():
        db_session.expire_all()
        db_session.refresh(obs)
        statements = []
        engine = db_session.get_bind()

        def track(*args):
            statements.append(args[2])

        event.listen(engine, "before_cursor_execute", track)
        try:
            pipeline._prepare_catalog(db_session, obs, get_settings(), WHEN)
        finally:
            event.remove(engine, "before_cursor_execute", track)
        return len(statements)

    count = query_count()
    for i in range(5):
        _stack(db_session, f"dizi {i}")
        db_session.add(Item(name=f"diğer {i}", detector_prompt="cup"))
    db_session.commit()
    assert query_count() == count

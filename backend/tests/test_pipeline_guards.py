"""Worker ve Redis kilidi korumaları (Görev 1.3: Y2, O8, O9) ve kitap yığını eşleştirmesi (Görev 1.4: D1).
GPU/Redis/Ollama yok: sahte Vision + bellekte SQLite."""

from contextlib import contextmanager
from datetime import datetime, timezone
from unittest import mock

import pytest
from PIL import Image

from app import gpulock
from app.gpulock import gpu_lock
from app.models import (
    Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting, Stack, StackMember,
)
from app.spatial import Box
from app.whereabouts import last_seen
from app.worker import pipeline
from app.worker.vision import Detection


# --- O9: silinmiş gözlem ---

def test_process_observation_missing_obs_returns_before_lock(monkeypatch):
    session = mock.Mock()
    session.get.return_value = None

    @contextmanager
    def fake_session():
        yield session

    lock = mock.Mock(side_effect=AssertionError("kilit alınmamalı"))
    v = mock.Mock()
    monkeypatch.setattr(pipeline, "SessionLocal", fake_session)
    monkeypatch.setattr(pipeline, "gpu_lock", lock)
    monkeypatch.setattr(pipeline, "_vision", v)
    pipeline.process_observation(404)  # çökmez
    lock.assert_not_called()
    v.detect.assert_not_called()
    session.commit.assert_not_called()


# --- Y2: konumu belirsiz tespit kaydedilmez, eski "son görüldü" korunur ---

DESK = Box(0, 50, 100, 100)
PHONE = Box(10, 30, 30, 55)     # masanın üst bandında: "üstünde" (maskesiz kutu kuralı)
CUP = Box(300, 0, 320, 20)      # masadan uzakta: ilişki yok


@pytest.fixture
def scene(db_session, tmp_path, monkeypatch):
    img = tmp_path / "oda.png"
    Image.new("RGB", (400, 200)).save(img)
    room = Room(name="oda")
    db_session.add(room)
    db_session.flush()
    desk = Anchor(room_id=room.id, name="çalışma masası", detector_prompt="desk")
    phone = Item(name="telefon", detector_prompt="phone", aliases=[])
    cup = Item(name="kupa", detector_prompt="cup", aliases=[])
    db_session.add_all([desk, phone, cup])
    db_session.flush()
    # kupa daha önce masanın üstünde görülmüş
    old_obs = Observation(room_id=room.id, source=ObservationSource.manual, status="done")
    db_session.add(old_obs)
    db_session.flush()
    db_session.add(Sighting(item_id=cup.id, observation_id=old_obs.id, anchor_id=desk.id, relation=Relation.on,
                            detail={}, seen_at=datetime(2026, 12, 1, tzinfo=timezone.utc)))
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path=str(img))
    db_session.add(obs)
    db_session.commit()

    def detect(image, prompts, *, imgsz=None):
        if imgsz is not None:
            assert imgsz == 640 and prompts == ["carpet", "desk", "rug"]
        table = {"desk": (DESK, 0.9), "phone": (PHONE, 0.8), "cup": (CUP, 0.7)}
        return [Detection(p, *table[p]) for p in prompts if p in table]

    v = mock.Mock()
    v.detect.side_effect = detect
    v.depth_map.return_value = None
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", mock.Mock(return_value=[]))
    monkeypatch.setattr(pipeline, "ask_on", mock.Mock(side_effect=AssertionError("VLM'e sorulmamalı")))
    return db_session, obs, desk, phone, cup


def test_uncertain_sighting_not_saved_and_last_seen_kept(scene):
    session, obs, desk, phone, cup = scene
    pipeline._process(session, obs)
    session.commit()

    new = session.query(Sighting).filter(Sighting.observation_id == obs.id).all()
    assert [(s.item_id, s.relation) for s in new] == [(phone.id, Relation.on)]
    place = last_seen(session, cup.id)
    assert place.text == "çalışma masası üstünde" and place.anchor_id == desk.id


def test_second_look_recovers_missing_desk_and_places_phone(scene):
    session, obs, desk, phone, _ = scene
    desk.detector_prompt = "desk, table"
    v = pipeline.vision()
    v.detect.side_effect = [[Detection("phone", PHONE, .8)], [], [Detection("table", DESK, .7)]]
    pipeline._process(session, obs)
    assert [c.kwargs for c in v.detect.call_args_list] == [{}, {}, {"imgsz": 640}]
    assert v.detect.call_args.args[1] == ["carpet", "desk", "rug", "table"]
    row = session.query(Sighting).filter_by(observation_id=obs.id).one()
    assert (row.item_id, row.anchor_id, row.relation) == (phone.id, desk.id, Relation.on)
    assert row.bbox == [10, 30, 30, 55]


def test_vlm_yes_keeps_sighting(scene, monkeypatch):
    """VLM 'evet' derse kayıt kalır: eleme _ask_vlm'den SONRA yapılır."""
    session, obs, desk, phone, cup = scene
    monkeypatch.setattr(pipeline, "vlm_candidate", lambda box, abox: box.x1 == CUP.x1)
    monkeypatch.setattr(pipeline, "ask_on", mock.Mock(return_value=True))
    pipeline._process(session, obs)
    session.commit()
    cup_rows = session.query(Sighting).filter(Sighting.observation_id == obs.id, Sighting.item_id == cup.id).all()
    assert len(cup_rows) == 1 and cup_rows[0].relation == Relation.on
    assert cup_rows[0].detail["source"] == "vlm"


# --- Kitap yığını eşleştirme: kitap sayısı tutarsa kaydet, tutmazsa kaydetme ---

SHELF = Box(0, 10, 200, 400)  # görüntü 450 piksel: kadraja değen kitaplıkta raf katı yazılmaz
BOOKS = [Box(50, 330, 100, 360), Box(50, 300, 100, 330)]  # alttaki, üstteki (tespit sırası karışık)


@pytest.fixture
def shelf_scene(db_session, tmp_path, monkeypatch):
    img = tmp_path / "kitaplik.png"
    Image.new("RGB", (300, 450)).save(img)
    room = Room(name="oda")
    db_session.add(room)
    db_session.flush()
    shelf = Anchor(room_id=room.id, name="kitaplık", detector_prompt="bookshelf", shelf_levels=4)
    db_session.add(shelf)
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path=str(img))
    db_session.add(obs)
    db_session.commit()

    def detect(image, prompts):
        out = [Detection("bookshelf", SHELF, 0.9)] if "bookshelf" in prompts else []
        if "book" in prompts:
            out += [Detection("book", b, 0.8) for b in BOOKS]
        return out

    v = mock.Mock()
    v.detect.side_effect = detect
    v.depth_map.return_value = None
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", mock.Mock(return_value=[]))
    monkeypatch.setattr(pipeline, "ask_on", mock.Mock(side_effect=AssertionError("VLM'e sorulmamalı")))

    monkeypatch.setattr(pipeline, "read_book_spines", mock.Mock(return_value=[]))

    def make_stack(titles):
        stack = Stack(name="yığın")
        db_session.add(stack)
        db_session.flush()
        items = []
        for pos, title in enumerate(titles, start=1):
            item = Item(name=title, detector_prompt="book", aliases=[])
            db_session.add(item)
            db_session.flush()
            db_session.add(StackMember(stack_id=stack.id, item_id=item.id, position=pos))
            items.append(item)
        db_session.commit()
        return stack, items

    return db_session, obs, shelf, make_stack


@pytest.mark.parametrize("shared", [False, True])
def test_cropped_shelf_fallback_before_detector_unload(shelf_scene, monkeypatch, shared):
    session, obs, shelf, _ = shelf_scene
    shelf.detector_prompt = "bookshelf, shelf"
    session.add(Item(name="Devlet", detector_prompt="book", aliases=[]))
    if shared:
        session.add(Item(name="raf", detector_prompt="shelf, rack", aliases=[]))
    session.commit()
    monkeypatch.setattr(pipeline.get_settings(), "support_prompts", ["keyboard"])
    v = pipeline.vision()

    def detect(image, prompts, *, imgsz=None):
        v.unload_detector.assert_not_called()
        if imgsz is not None:
            assert imgsz == 640 and prompts == ["bookshelf", "shelf"]
            return [Detection("bookshelf", Box(10, 0, 290, 440), .8)]
        if "bookshelf" in prompts:
            return [Detection("shelf", Box(0, 0, 260, 250), .9)]
        return []

    v.detect.side_effect = detect
    pipeline._process(session, obs)
    assert [c[0] for c in v.method_calls] == [
        "detect", "detect", "detect", "unload_detector", "depth_map", "unload_depth", "unload",
    ]
    assert v.detect.call_args_list[-1].kwargs == {"imgsz": 640}
    # Ortak istemde ilk kutu da birleşime katılır, aksi halde yalnızca yedek kalır.
    bottom = pipeline.read_book_spines.call_args_list[0].args[1]
    assert (bottom.x1, bottom.x2, bottom.y2) == (0 if shared else 10, 290, 440)


@pytest.mark.parametrize("levels, count", [(None, 1), (4, 2)])
def test_cropped_box_skips_fallback_for_desk_or_multiple_shelves(shelf_scene, levels, count):
    session, obs, anchor, _ = shelf_scene
    anchor.shelf_levels = levels
    if levels is None:
        anchor.detector_prompt = "desk"
    if count == 2:
        session.add(Anchor(room_id=obs.room_id, name="ikinci kitaplık", detector_prompt="bookshelf", shelf_levels=4))
    session.commit()
    v = pipeline.vision()
    v.detect.side_effect = lambda image, prompts, *, imgsz=None: (
        [Detection(anchor.detector_prompt, Box(0, 0, 260, 250), .9)] if anchor.detector_prompt in prompts else []
    )
    pipeline._process(session, obs)
    # Kesik masa için de yalnızca normal mobilya geçişi var, kitaplık yedeği yok.
    expected = [mock.call(mock.ANY, ["carpet", "desk", "rug"], imgsz=640)] if levels is None else []
    assert [call for call in v.detect.call_args_list if "imgsz" in call.kwargs] == expected


def test_book_stack_matching_count_saves_positions(shelf_scene):
    session, obs, shelf, make_stack = shelf_scene
    stack, (top, bottom) = make_stack(["Oblomov", "Devlet"])
    pipeline._process(session, obs)
    session.commit()

    rows = {s.item_id: s for s in session.query(Sighting).filter(Sighting.observation_id == obs.id)}
    assert set(rows) == {top.id, bottom.id}
    for item, pos in ((top, 1), (bottom, 2)):
        sg = rows[item.id]
        assert (sg.anchor_id, sg.relation, sg.stack_id) == (shelf.id, Relation.inside, stack.id)
        assert sg.detail["stack_position"] == pos and sg.detail["stack_size"] == 2
        assert sg.detail["shelf_level"] == 1
    # üstteki kitap üstteki kutuya eşlendi (y küçük = yukarıda)
    assert rows[top.id].bbox[1] == BOOKS[1].y1 and rows[bottom.id].bbox[1] == BOOKS[0].y1
    pipeline.read_book_spines.assert_not_called()


def test_book_stack_count_mismatch_saves_nothing(shelf_scene):
    session, obs, _, make_stack = shelf_scene
    make_stack(["Oblomov", "Devlet", "Karamazov Kardeşler"])  # 3 kayıtlı, 2 tespit: emin değiliz
    pipeline._process(session, obs)
    session.commit()
    assert session.query(Sighting).filter(Sighting.observation_id == obs.id).count() == 0


def test_shelf_spines_after_unload_in_original_coordinates(shelf_scene, monkeypatch):
    session, obs, shelf, _ = shelf_scene
    item = Item(name="Oblomov", detector_prompt="book", aliases=["Gonçarov"])
    session.add(item)
    session.commit()
    monkeypatch.setattr(pipeline.get_settings(), "max_image_side", 225)
    v = pipeline.vision()
    v.detect.side_effect = lambda img, prompts: (
        [Detection("bookshelf", Box(0, 5, 100, 205), 0.9)] if "bookshelf" in prompts else []
    )

    def read(image, box, names, **kwargs):
        v.unload.assert_called_once()
        assert image.size == (300, 450) and box.x2 == 200
        assert kwargs == {"orientation": "shelf", "pad_frac": 0}
        assert names == ["Oblomov"]
        return ["Gonçarov"] if box.y1 == 202 else []

    pipeline.read_book_spines.side_effect = read
    pipeline._process(session, obs)
    session.commit()
    sg = session.query(Sighting).one()
    assert (sg.item_id, sg.relation, sg.anchor_id) == (item.id, Relation.inside, shelf.id)
    assert sg.detail == {"shelf_level": 2, "source": "vlm_spine"}
    assert sg.bbox == [0, 202, 200, 318]
    assert pipeline.read_book_spines.call_count == 4


def test_overlapping_shelf_spines_keep_one_location_without_level(shelf_scene):
    session, obs, shelf, make_stack = shelf_scene
    _, items = make_stack(["Oblomov", "Devlet", "Beyaz Geceler"])
    pipeline.read_book_spines.side_effect = [["Devlet"], ["Devlet"], [], []]
    pipeline._process(session, obs)
    session.commit()
    row = session.query(Sighting).one()
    assert (row.item_id, row.anchor_id, row.relation) == (items[1].id, shelf.id, Relation.inside)
    assert row.detail == {"source": "vlm_spine"}
    assert pipeline.read_book_spines.call_count == 4


def test_ambiguous_shelf_spines_skipped(shelf_scene):
    session, obs, _, make_stack = shelf_scene
    session.add(Anchor(room_id=obs.room_id, name="İkinci", detector_prompt="shelf", shelf_levels=1))
    make_stack(["Oblomov", "Devlet", "Beyaz Geceler"])
    pipeline.vision().detect.side_effect = lambda img, prompts: [
        Detection("bookshelf", SHELF, 0.9), Detection("shelf", Box(210, 10, 295, 400), 0.8),
    ] if "bookshelf" in prompts else []
    pipeline.read_book_spines.side_effect = [["Devlet"], ["Devlet"], [], [], ["Devlet"]]
    pipeline._process(session, obs)
    session.commit()
    assert pipeline.read_book_spines.call_count == 5
    assert session.query(Sighting).count() == 0


@pytest.fixture
def single_book_on_desk(shelf_scene, monkeypatch):
    """O14: Katalogda yığına ait olmayan tek kitap, masada kimliği belirsiz tek kitap kutusu."""
    session, obs, desk, _ = shelf_scene
    desk.name, desk.shelf_levels, desk.detector_prompt = "masa", None, "desk"
    book = Item(name="Nutuk", detector_prompt="book")
    session.add(book)
    session.commit()
    monkeypatch.setattr(pipeline.get_settings(), "vlm_enabled", True)
    pipeline.vision().detect.side_effect = lambda img, prompts, *, imgsz=None: (
        [Detection("desk", DESK, 0.9), Detection(book.detector_prompt, Box(10, 40, 60, 55), 0.8)]
        if "desk" in prompts and imgsz is None else []
    )
    return session, obs, desk, book


@pytest.mark.parametrize("prompt", ["book", "books"])
def test_unreferenced_book_without_spine_is_not_saved(single_book_on_desk, prompt):
    session, obs, _, book = single_book_on_desk
    book.detector_prompt = prompt
    pipeline._process(session, obs)
    session.commit()
    assert session.query(Sighting).count() == 0
    pipeline.read_book_spines.assert_called_once()


def test_unreferenced_book_identified_by_spine(single_book_on_desk):
    session, obs, desk, book = single_book_on_desk
    pipeline.read_book_spines.return_value = ["Nutuk"]
    pipeline._process(session, obs)
    session.commit()
    sg = session.query(Sighting).one()
    assert (sg.item_id, sg.anchor_id, sg.relation) == (book.id, desk.id, Relation.on)
    assert sg.detail["source"] == "vlm_spine"


def test_referenced_book_identified_by_embedding(single_book_on_desk):
    session, obs, desk, book = single_book_on_desk
    vector = [1.0] + [0.0] * (pipeline.get_settings().embed_dim - 1)
    book.references.append(ItemReference(image_path="kapak.jpg", embedding=vector))
    pipeline.vision().embed.return_value = [vector]
    pipeline._process(session, obs)
    session.commit()
    sg = session.query(Sighting).one()
    assert (sg.item_id, sg.anchor_id, sg.relation) == (book.id, desk.id, Relation.on)
    assert sg.detail["match_distance"] == 0
    pipeline.read_book_spines.assert_not_called()


@pytest.mark.parametrize("enabled", [True, False])
def test_spines_on_desk(shelf_scene, monkeypatch, enabled):
    session, obs, desk, make_stack = shelf_scene
    desk.shelf_levels, desk.detector_prompt = None, "desk"
    stack, (bottom, top) = make_stack(["Devlet", "Oblomov"])
    monkeypatch.setattr(pipeline.get_settings(), "vlm_enabled", enabled)
    v = pipeline.vision()
    v.detect.side_effect = lambda img, prompts, *, imgsz=None: (
        [Detection("desk", DESK, 0.9), Detection("books", PHONE, 0.5)] if "desk" in prompts and imgsz is None else []
    )
    pipeline.read_book_spines.return_value = ["Oblomov", "Devlet", "Uydurma"]
    pipeline._process(session, obs)
    session.commit()
    assert {"book", "books"} <= set(v.detect.call_args_list[0].args[1])
    if not enabled:
        pipeline.read_book_spines.assert_not_called()
        assert session.query(Sighting).count() == 0
        return
    v.unload.assert_called_once()
    pipeline.read_book_spines.assert_called_once()
    rows = {sg.item_id: sg for sg in session.query(Sighting)}
    assert set(rows) == {bottom.id, top.id}
    for item in (top, bottom):
        sg = rows[item.id]
        assert (sg.anchor_id, sg.relation, sg.stack_id) == (desk.id, Relation.on, stack.id)
        # Tek "books" kutusu görüldü, üç başlık okundu, ikisi katalogda: sayılar tutmadığı için sıra güvenilir değil.
        # Konum korunur, stack_position ve stack_size yazılmaz (Görev 7.3).
        assert sg.detail == {"source": "vlm_spine"}


@pytest.mark.parametrize("answer", [True, False])
def test_stack_needs_confirmed_support(shelf_scene, monkeypatch, answer):
    session, obs, desk, make_stack = shelf_scene
    desk.shelf_levels, desk.detector_prompt = None, "desk"
    make_stack(["Devlet", "Oblomov"])
    v = pipeline.vision()
    v.detect.side_effect = lambda img, prompts, *, imgsz=None: (
        [Detection("desk", DESK, 0.9), Detection("books", Box(10, 50, 40, 95), 0.5)]
        if "desk" in prompts and imgsz is None else []
    )
    monkeypatch.setattr(pipeline, "ask_on", mock.Mock(return_value=answer))
    pipeline.read_book_spines.return_value = ["Devlet", "Oblomov"]
    pipeline._process(session, obs)
    session.commit()
    pipeline.ask_on.assert_called_once()
    assert session.query(Sighting).count() == (2 if answer else 0)


# --- O8: gpu_lock kendi açtığı Redis istemcisini kapatır ---

def _client(acquire=True, acquire_error=None):
    lock = mock.Mock()
    if acquire_error:
        lock.acquire.side_effect = acquire_error
    else:
        lock.acquire.return_value = acquire
    client = mock.Mock()
    client.lock.return_value = lock
    return client, lock


def test_gpu_lock_closes_owned_client(monkeypatch):
    client, lock = _client()
    monkeypatch.setattr(gpulock.Redis, "from_url", mock.Mock(return_value=client))
    with gpu_lock():
        client.close.assert_not_called()
    lock.release.assert_called_once()
    client.close.assert_called_once()


def test_gpu_lock_closes_owned_client_on_error_and_unreachable(monkeypatch):
    from redis.exceptions import ConnectionError as RedisConnectionError

    client, _ = _client(acquire_error=RedisConnectionError("Redis yok"))
    monkeypatch.setattr(gpulock.Redis, "from_url", mock.Mock(return_value=client))
    with pytest.raises(ValueError):
        with gpu_lock():
            raise ValueError("iş düştü")
    client.close.assert_called_once()


def test_gpu_lock_does_not_close_callers_client():
    client, _ = _client()
    with gpu_lock(client=client):
        pass
    client.close.assert_not_called()


def test_gpu_lock_close_error_does_not_crash(monkeypatch):
    from redis.exceptions import ConnectionError as RedisConnectionError

    client, _ = _client()
    client.close.side_effect = RedisConnectionError("kapanmadı")
    monkeypatch.setattr(gpulock.Redis, "from_url", mock.Mock(return_value=client))
    with gpu_lock():
        pass

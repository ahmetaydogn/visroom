"""Görev 7.3: worker yanlış konum kapıları, gerçek çekim zamanı, video/OCR/Whisper düzeltmeleri ve ölçüm araçları.
GPU, Redis, Ollama ve FFmpeg gerektirmez."""

import base64
import importlib.util
import io
import json
import logging
import subprocess
import sys
import weakref
from contextlib import contextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from PIL import Image
from rq.timeouts import JobTimeoutException
from sqlalchemy import delete, event

from app import config, degerlendir_esya, degerlendir_kitaplik, gpulock, kesfet, spatial
from app.config import Settings
from app.models import (
    Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting, Stack, StackMember,
)
from app.spatial import Box
from app.worker import matching, pipeline, speech, video, vision, vlm
from app.worker.vision import Detection, Vision

H, W = 200, 200
Y, X = np.mgrid[:H, :W]
SLOPED = np.where(Y >= 100, 1 + 0.01 * Y, 0.2)  # 100. satırdan aşağısı yatay masa tablası
NOISE = np.random.default_rng(42).uniform(size=(H, W))  # yatay düzlem çıkmayan derinlik


WALL = 2 - 0.005 * Y                                    # pürüzsüz ama yatay olmayan yüzey


def rect(left, top, right, bottom):
    mask = np.zeros((H, W), dtype=bool)
    mask[top:bottom, left:right] = True
    return Box(left, top, right, bottom, mask=mask)


def unit(index):
    vector = [0.0] * Settings(_env_file=None).embed_dim
    vector[index] = 1.0
    return vector


@pytest.fixture
def scene(db_session, tmp_path, monkeypatch):
    """200x200 boş fotoğraf, tek oda ve sahte Vision. Tespitler gerçek modeldeki gibi isteme göre süzülür."""
    path = tmp_path / "oda.png"
    Image.new("RGB", (W, H)).save(path)
    settings = Settings(
        _env_file=None, support_prompts=[], distractor_prompts=[], vlm_enabled=False, max_image_side=400,
        media_dir=str(tmp_path / "media"),
    )
    room = Room(name="oda")
    db_session.add(room)
    db_session.flush()
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path=str(path))
    db_session.add(obs)
    db_session.commit()

    v = Mock()
    v.depth_map.return_value = None
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)
    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    monkeypatch.setattr(pipeline, "gpu_lock", Mock(side_effect=lambda **kwargs: nullcontext()))
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", Mock())
    monkeypatch.setattr(pipeline, "ask_on", Mock(return_value=None))
    monkeypatch.setattr(pipeline, "read_book_spines", Mock(return_value=[]))
    monkeypatch.setattr(pipeline, "find_missing_items", Mock(return_value={}))
    s = SimpleNamespace(session=db_session, settings=settings, room=room, obs=obs, v=v, path=path, detections=[])
    v.detect.side_effect = lambda image, prompts, **kwargs: [d for d in s.detections if d.prompt in prompts]

    def add(*rows):
        db_session.add_all(rows)
        db_session.commit()
        return rows if len(rows) > 1 else rows[0]

    def anchor(name, prompt, **kwargs):
        return add(Anchor(room_id=room.id, name=name, detector_prompt=prompt, **kwargs))

    def item(name, prompt, *vectors):
        row = Item(name=name, detector_prompt=prompt)
        row.references = [ItemReference(image_path=f"{name}{i}.jpg", embedding=e) for i, e in enumerate(vectors)]
        return add(row)

    def stack(name, *titles):
        row = Stack(name=name)
        for position, title in enumerate(titles, 1):
            row.members.append(StackMember(item=Item(name=title, detector_prompt="book"), position=position))
        return add(row)

    def run(*detections):
        s.detections = [Detection(prompt, box, conf) for prompt, box, conf in detections]
        pipeline._process(db_session, obs)
        db_session.commit()
        return {sg.item_id: sg for sg in db_session.query(Sighting).filter_by(observation_id=obs.id)}

    locate = pipeline._locate
    s.anchor_boxes = {}  # son karede çapalara verilen kutular

    def spy(item_id, obs, box, anchor_boxes, *args, **kwargs):
        s.anchor_boxes = {aid: (b.x1, b.y1, b.x2, b.y2) for aid, b in anchor_boxes.items()}
        return locate(item_id, obs, box, anchor_boxes, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_locate", spy)
    s.anchor, s.item, s.stack, s.run = anchor, item, stack, run
    return s


DESK = Box(0, 100, 150, 180)
ON_DESK = Box(20, 70, 50, 110)     # tabanı masanın üst bandında: maskesiz kutu kuralıyla "üstünde"
OVER_DESK = Box(60, 110, 90, 170)  # masa kutusuyla örtüşen, geometrinin karar veremediği eşya


# --------------------------------------------------------------------------- çoklu çapa koruması

def test_anchor_group_without_embeddings_is_skipped(scene, caplog):
    scene.anchor("sol masa", "desk", embedding=unit(0))
    scene.anchor("sağ masa", "desk")  # gömmesi yok: hangi kutunun hangisi olduğu bilinemez
    scene.item("telefon", "phone")
    assert scene.run(("desk", DESK, 0.9), ("desk", Box(155, 100, 200, 180), 0.8), ("phone", ON_DESK, 0.8)) == {}
    assert "sol masa, sağ masa" in caplog.text and "atlandı" in caplog.text
    scene.v.embed.assert_not_called()


def test_anchor_group_with_embeddings_is_matched_by_appearance(scene):
    left = scene.anchor("sol masa", "desk", embedding=unit(0))
    right = scene.anchor("sağ masa", "desk", embedding=unit(1))
    phone = scene.item("telefon", "phone")
    # İkinci kutu aynı masanın ikinci tespitidir: sol masaya görünüşte daha yakın olsa da ona verilmez.
    between = [0.8 * a + 0.6 * b for a, b in zip(unit(0), unit(1))]
    farther = [0.6 * a + 0.8 * b for a, b in zip(unit(0), unit(2))]
    scene.v.embed.return_value = [unit(1), between, farther]
    rows = scene.run(
        ("desk", DESK, 0.9), ("desk", Box(2, 100, 150, 180), 0.8), ("desk", Box(155, 100, 200, 180), 0.7),
        ("phone", ON_DESK, 0.8),
    )
    assert rows[phone.id].anchor_id == right.id
    assert scene.anchor_boxes == {right.id: (0, 100, 150, 180), left.id: (155, 100, 200, 180)}


@pytest.mark.parametrize("second", [None, Box(5, 100, 150, 180)])
def test_anchor_groups_do_not_share_a_box(scene, second):
    """"desk, table" ile "coffee table, table" aynı masayı (veya onun ikinci kutusunu) paylaşmaz."""
    desk = scene.anchor("masa", "desk, table")
    scene.anchor("sehpa", "coffee table, table")
    phone = scene.item("telefon", "phone")
    detections = [("table", DESK, 0.9), ("phone", ON_DESK, 0.8)]
    if second is not None:
        detections.append(("coffee table", second, 0.6))
    rows = scene.run(*detections)
    assert rows[phone.id].anchor_id == desk.id
    assert scene.anchor_boxes == {desk.id: (0, 100, 150, 180)}


def test_second_anchor_group_uses_its_own_box(scene):
    scene.anchor("masa", "desk, table")
    coffee = scene.anchor("sehpa", "coffee table, table")
    phone = scene.item("telefon", "phone")
    rows = scene.run(
        ("table", Box(0, 20, 90, 60), 0.9), ("table", Box(100, 120, 200, 180), 0.7),
        ("phone", Box(120, 90, 150, 130), 0.8),
    )
    assert rows[phone.id].anchor_id == coffee.id


def test_catalog_queries_are_ordered(scene):
    scene.anchor("ikinci", "desk", id=7)
    scene.anchor("ilk", "desk", id=3)
    statements = []
    engine = scene.session.get_bind()

    def record(conn, cursor, statement, *args):
        statements.append(statement)

    event.listen(engine, "before_cursor_execute", record)
    try:
        catalog = pipeline._prepare_catalog(scene.session, scene.obs, scene.settings, datetime(2026, 12, 1))
    finally:
        event.remove(engine, "before_cursor_execute", record)
    assert list(catalog.anchor_by_id) == [a.id for a in catalog.anchors_by_prompt["desk"]] == [3, 7]
    assert any("FROM anchors" in sql and "ORDER BY anchors.id" in sql for sql in statements)


# --------------------------------------------------------------------------- aynı nesnenin iki kutusu

def test_box_iou():
    a = Box(0, 0, 10, 10)
    assert spatial.box_iou(a, a) == pytest.approx(1)
    assert spatial.box_iou(a, Box(5, 0, 15, 10)) == pytest.approx(1 / 3)
    assert spatial.box_iou(a, Box(20, 0, 30, 10)) == spatial.box_iou(Box(0, 0, 0, 0), Box(0, 0, 0, 0)) == 0
    assert degerlendir_esya.box_iou is spatial.box_iou


def test_assign_greedy_conflicts():
    costs = {(1, 10): 0.1, (2, 11): 0.2, (2, 12): 0.3}
    assert matching.assign_greedy(costs, 1.0) == {1: 10, 2: 11}
    assert matching.assign_greedy(costs, 1.0, {10: {11}}) == {1: 10, 2: 12}


@pytest.mark.parametrize("referenced", [True, False])
@pytest.mark.parametrize("second, count", [(Box(21, 70, 51, 110), 1), (Box(100, 70, 130, 110), 2)])
def test_one_object_with_two_boxes_goes_to_one_item(scene, referenced, second, count):
    scene.anchor("masa", "desk")
    vectors = [unit(0)] if referenced else []
    thermos = scene.item("termos", "thermos", *vectors)
    scene.item("su şişesi", "water bottle", *vectors)
    scene.v.embed.side_effect = lambda crops: [unit(0)] * len(crops)
    rows = scene.run(("desk", DESK, 0.9), ("thermos", ON_DESK, 0.8), ("water bottle", second, 0.7))
    assert len(rows) == count and thermos.id in rows


def test_referenced_match_blocks_duplicate_box_for_generic_item(scene):
    scene.anchor("masa", "desk")
    thermos = scene.item("termos", "thermos", unit(0))
    scene.item("su şişesi", "water bottle")
    scene.v.embed.side_effect = lambda crops: [unit(0)] * len(crops)
    rows = scene.run(("desk", DESK, 0.9), ("thermos", ON_DESK, 0.3), ("water bottle", ON_DESK, 0.95))
    assert set(rows) == {thermos.id}


def test_generic_items_prefer_confident_box_not_registration_order(scene):
    scene.anchor("masa", "desk")
    scene.item("termos", "thermos")
    bottle = scene.item("su şişesi", "water bottle")
    rows = scene.run(("desk", DESK, 0.9), ("thermos", ON_DESK, 0.4), ("water bottle", ON_DESK, 0.9))
    assert set(rows) == {bottle.id} and rows[bottle.id].confidence == pytest.approx(0.63)


# --------------------------------------------------------------------------- gömülmemiş referans

def test_item_with_pending_embedding_never_uses_generic_box(scene):
    scene.anchor("masa", "desk")
    scene.item("termos", "thermos", None)
    assert scene.run(("desk", DESK, 0.9), ("thermos", ON_DESK, 0.9)) == {}


def test_pending_embedding_keeps_shared_prompt_ambiguous(scene, caplog):
    """Şişe, gömmesi bekleyen termosun kendisi olabilir: ortak istemli referanssız eşyaya verilmez."""
    scene.anchor("masa", "desk")
    scene.item("termos", "bottle", None)
    scene.item("su şişesi", "bottle")
    assert scene.run(("desk", DESK, 0.9), ("bottle", ON_DESK, 0.9)) == {}
    assert "ortak" in caplog.text


# --------------------------------------------------------------------------- kitap yığınları

BOOK_PAIR = [("book", Box(20, 82, 70, 97), 0.8), ("book", Box(20, 97, 70, 112), 0.8)]
OTHER_PAIR = [("book", Box(100, 82, 145, 97), 0.8), ("book", Box(100, 97, 145, 112), 0.8)]


def test_single_unambiguous_stack_is_saved(scene):
    desk = scene.anchor("masa", "desk")
    stack = scene.stack("yığın", "Oblomov", "Devlet")
    rows = scene.run(("desk", DESK, 0.9), *BOOK_PAIR)
    assert {sg.stack_id for sg in rows.values()} == {stack.id} and {sg.anchor_id for sg in rows.values()} == {desk.id}
    assert {sg.detail["stack_position"]: sg.bbox[1] for sg in rows.values()} == {1: 82, 2: 97}


@pytest.mark.parametrize("stacks, books", [
    ([("Oblomov",)], BOOK_PAIR[:1]),                                 # tek kitap yığın değildir
    ([("Oblomov", "Devlet"), ("Nutuk", "Sefiller")], BOOK_PAIR),     # aynı boyda iki kayıtlı yığın
    ([("Oblomov", "Devlet")], BOOK_PAIR + OTHER_PAIR),               # sahnede aynı boyda iki grup
])
def test_ambiguous_stacks_are_left_to_spine_reading(scene, stacks, books):
    scene.anchor("masa", "desk")
    for i, titles in enumerate(stacks):
        scene.stack(f"yığın {i}", *titles)
    assert scene.run(("desk", DESK, 0.9), *books) == {}


def test_stacks_with_different_sizes_are_independent(scene):
    scene.anchor("masa", "desk")
    pair = scene.stack("ikili", "Oblomov", "Devlet")
    scene.stack("üçlü", "Nutuk", "Sefiller", "Suç ve Ceza")
    rows = scene.run(("desk", DESK, 0.9), *BOOK_PAIR)
    assert {sg.stack_id for sg in rows.values()} == {pair.id} and len(rows) == 2


@pytest.mark.parametrize("raw, boxes, positions", [
    (["Oblomov", "Devlet"], BOOK_PAIR, [1, 2]),
    (["Oblomov", "Devlet"], BOOK_PAIR + [("books", Box(20, 82, 70, 112), 0.6)], [1, 2]),  # sarmalayan kutu sayılmaz
    (["Oblomov", "Tanınmayan Kapak", "Devlet"], BOOK_PAIR, None),     # okunan 3, görülen 2
    (["Oblomov", "Tanınmayan Kapak"], BOOK_PAIR, None),               # biri katalogda yok
    (["Oblomov", "Devlet"], [("books", Box(20, 82, 70, 112), 0.6)], None),  # tek kutudan sayı bilinemez
    (["Oblomov"], BOOK_PAIR[1:], None),                               # tek kitap
])
def test_spine_pile_positions_need_equal_counts(scene, raw, boxes, positions):
    desk = scene.anchor("masa", "desk")
    titles = {scene.item(title, "book").id: title for title in ("Oblomov", "Devlet")}
    scene.settings.vlm_enabled = True
    pipeline.read_book_spines.return_value = raw
    pipeline.ask_on.return_value = True
    rows = scene.run(("desk", DESK, 0.9), *boxes)
    assert {titles[item_id] for item_id in rows} == {title for title in raw if title in titles.values()}
    assert all((sg.anchor_id, sg.relation) == (desk.id, Relation.on) for sg in rows.values())  # konum korunur
    if positions is None:
        # describe() anahtarın varlığına bakar: None yazmak yerine hiç yazılmamalı.
        assert all(not {"stack_position", "stack_size"} & set(sg.detail) for sg in rows.values())
    else:
        found = {titles[item_id]: sg.detail for item_id, sg in rows.items()}
        assert [found[title]["stack_position"] for title in raw] == positions
        assert {detail["stack_size"] for detail in found.values()} == {len(positions)}


def test_count_books():
    single, below = Box(0, 0, 50, 10), Box(0, 10, 50, 20)
    assert spatial.count_books([]) == 0
    assert spatial.count_books([single, below, Box(1, 0, 50, 10), Box(0, 0, 50, 20)]) == 2
    assert spatial.count_books([Box(0, 0, 50, 20)]) == 1


# --------------------------------------------------------------------------- kesik kitaplık, raf sayısı, raf-masa çakışması

@pytest.mark.parametrize("box, clipped", [
    (Box(0, 4, 50, 150), True), (Box(0, 5, 50, 150), False),
    (Box(0, 50, 50, 196), True), (Box(0, 50, 50, 195), False),
])
def test_edge_clip_margin(box, clipped):
    assert spatial.is_edge_clipped(box, 200) is clipped


@pytest.mark.parametrize("shelf, level", [(Box(0, 10, 150, 190), 2), (Box(0, 0, 150, 190), None),
                                          (Box(0, 10, 150, 200), None)])
def test_clipped_shelf_keeps_inside_without_level(scene, shelf, level):
    anchor = scene.anchor("kitaplık", "bookshelf", shelf_levels=2)
    phone = scene.item("telefon", "phone")
    sg = scene.run(("bookshelf", shelf, 0.9), ("phone", Box(20, 40, 50, 70), 0.8))[phone.id]
    assert (sg.relation, sg.anchor_id, sg.detail.get("shelf_level")) == (Relation.inside, anchor.id, level)
    assert ("shelf_level" in sg.detail) == (level is not None)


@pytest.mark.parametrize("top, detail", [(10, {"shelf_level": 1, "source": "vlm_spine"}), (0, {"source": "vlm_spine"})])
def test_clipped_shelf_spines_have_no_level(scene, top, detail):
    scene.anchor("kitaplık", "bookshelf", shelf_levels=1)
    book = scene.item("Devlet", "book")
    scene.settings.vlm_enabled = True
    pipeline.read_book_spines.return_value = ["Devlet"]
    sg = scene.run(("bookshelf", Box(0, top, 150, 190), 0.9))[book.id]
    assert sg.relation == Relation.inside and sg.detail == detail


@pytest.mark.parametrize("levels, expected", [(None, False), (-1, False), (0, False), (1, True), (5, True)])
def test_non_positive_shelf_levels_are_not_shelves(levels, expected):
    # Yeni şema bu satırları reddeder. Eski kayıtlar için worker'ın kendisi de çökmemeli.
    assert spatial.is_shelf(levels) is expected
    anchors = {1: Anchor(id=1, name="raf", detector_prompt="shelf", shelf_levels=levels)}
    sg = pipeline._locate(1, SimpleNamespace(id=1), Box(20, 40, 50, 70), {1: Box(0, 10, 150, 190)}, anchors, 0.8)
    assert (sg.relation == Relation.inside) is expected


def test_verified_desk_beats_blind_shelf_box(scene):
    """Kitaplığın önündeki masada duran eşya kitaplık kutusunun da içindedir: doğrulanmadan rafa yazılmaz."""
    scene.anchor("kitaplık", "bookshelf", shelf_levels=3)
    desk = scene.anchor("masa", "desk")
    cup, vase = scene.item("kupa", "cup"), scene.item("vazo", "vase")
    scene.v.depth_map.return_value = SLOPED
    detections = [
        ("bookshelf", Box(0, 10, 200, 190), 0.9), ("desk", rect(0, 110, 200, 190), 0.9),
        ("cup", rect(60, 120, 90, 160), 0.8), ("vase", rect(20, 20, 40, 60), 0.8),
    ]
    rows = scene.run(*detections)
    assert set(rows) == {vase.id}  # masadan uzaktaki eşya rafta kalır
    assert rows[vase.id].relation == Relation.inside and rows[vase.id].detail["shelf_level"] == 3

    scene.session.query(Sighting).delete()
    scene.settings.vlm_enabled = True
    pipeline.ask_on.return_value = True
    rows = scene.run(*detections)
    pipeline.ask_on.assert_called_once()  # yalnızca çelişen eşya sorulur
    assert (rows[cup.id].relation, rows[cup.id].anchor_id) == (Relation.on, desk.id)


def test_verified_surface_needs_mask_depth_and_plane():
    desk, cup = rect(0, 100, 200, 190), rect(60, 120, 90, 160)
    assert spatial.on_verified_surface(cup, [desk], SLOPED)
    assert not spatial.on_verified_surface(cup, [desk], None)
    assert not spatial.on_verified_surface(cup, [desk], NOISE)
    assert not spatial.on_verified_surface(cup, [Box(0, 100, 200, 190)], SLOPED)
    assert not spatial.on_verified_surface(rect(20, 10, 40, 50), [desk], SLOPED)


# --------------------------------------------------------------------------- düzlemsiz maske

def test_support_needs_plane_when_depth_exists():
    desk, cup = rect(0, 100, 200, 190), rect(60, 120, 90, 160)
    assert spatial.support_score(cup, desk) == 1.0  # derinlik yoksa eski 2B davranış
    assert spatial.support_score(cup, desk, SLOPED) > 0
    assert spatial.support_score(cup, desk, NOISE) == 0.0
    assert spatial.relation(cup, desk)[0] == Relation.on
    leaning = Box(0, 100, 200, 190, mask=desk.mask, support=desk.mask)
    assert spatial.contact_score(cup, leaning.support, WALL) > 0
    for anchor, depth in ((desk, NOISE), (desk, WALL), (leaning, NOISE), (leaning, WALL)):
        # Destek bölgesine temas da düzlemin yerine geçmez.
        found = spatial.relation(cup, anchor, depth)
        assert found is None or found[0] != Relation.on
        assert spatial.surface_undecided(cup, anchor, depth)
    assert spatial.vlm_candidate(cup, desk)
    assert not spatial.surface_undecided(cup, desk, SLOPED) and not spatial.surface_undecided(cup, desk, None)


@pytest.mark.parametrize("depth, relation", [(None, Relation.on), (SLOPED, Relation.on), (NOISE, None)])
def test_planeless_desk_is_left_to_vlm(scene, depth, relation):
    desk = scene.anchor("masa", "desk")
    cup = scene.item("kupa", "cup")
    scene.v.depth_map.return_value = depth
    detections = [("desk", rect(0, 100, 200, 190), 0.9), ("cup", rect(60, 120, 90, 160), 0.8)]
    rows = scene.run(*detections)
    assert {i: sg.relation for i, sg in rows.items()} == ({cup.id: relation} if relation else {})

    scene.session.query(Sighting).delete()
    scene.settings.vlm_enabled = True
    pipeline.ask_on.return_value = True
    rows = scene.run(*detections)
    assert (rows[cup.id].relation, rows[cup.id].anchor_id) == (Relation.on, desk.id)
    assert pipeline.ask_on.called == (relation is None)


# --------------------------------------------------------------------------- VLM kararları

def test_vlm_yes_recomputes_neighbors(scene):
    desk, chair = scene.anchor("masa", "desk"), scene.anchor("sandalye", "chair")
    cup = scene.item("kupa", "cup")
    detections = [("desk", DESK, 0.9), ("chair", Box(95, 105, 160, 175), 0.9), ("cup", OVER_DESK, 0.8)]
    scene.settings.vlm_enabled = True
    pipeline.ask_on.return_value = True
    sg = scene.run(*detections)[cup.id]
    assert (sg.anchor_id, sg.relation) == (desk.id, Relation.on) and chair.id != desk.id
    assert sg.detail == {"neighbors": ["sandalye"], "source": "vlm"}


def test_vlm_yes_drops_confirmed_anchor_from_neighbors(monkeypatch):
    """Tek komşu onaylanan masanın kendisiyse "masa üstünde, masa yanında" kalmamalı."""
    anchors = {1: Anchor(id=1, name="masa", detector_prompt="desk")}
    sg = Sighting(item_id=1, relation=None, confidence=0.5, detail={"neighbors": ["masa"]})
    monkeypatch.setattr(pipeline, "ask_on", Mock(return_value=True))
    pipeline._ask_vlm(Image.new("RGB", (W, H)), [(sg, OVER_DESK, "cup")], {1: DESK}, anchors)
    assert (sg.relation, sg.anchor_id, sg.detail) == (Relation.on, 1, {"source": "vlm"})


@pytest.mark.parametrize("answer", [None, False])
def test_vlm_no_or_unsure_clears_weak_relation(scene, answer):
    scene.anchor("masa", "desk")
    cup = scene.item("kupa", "cup")
    detections = [("desk", DESK, 0.9), ("cup", Box(60, 145, 90, 175), 0.8)]
    rows = scene.run(*detections)  # VLM kapalıyken geometrinin zayıf kararı
    assert rows[cup.id].relation == Relation.under
    scene.session.query(Sighting).delete()
    scene.settings.vlm_enabled = True
    pipeline.ask_on.return_value = answer
    assert scene.run(*detections) == {}
    pipeline.ask_on.assert_called_once()


def test_ask_vlm_clears_all_location_fields(monkeypatch):
    anchors = {1: Anchor(id=1, name="masa", detector_prompt="desk")}
    sg = Sighting(item_id=1, anchor_id=1, relation=Relation.under, confidence=0.5,
                  detail={"neighbors": ["masa"], "match_distance": 0.1})
    monkeypatch.setattr(pipeline, "ask_on", Mock(return_value=None))
    pipeline._ask_vlm(Image.new("RGB", (W, H)), [(sg, OVER_DESK, "cup")], {1: DESK}, anchors)
    assert (sg.relation, sg.anchor_id) == (None, None)
    assert sg.detail == {"neighbors": [], "match_distance": 0.1} and sg.confidence == 0.5


def test_weak_relation_without_overlap_is_not_touched(scene):
    """Masanın yanındaki eşya VLM adayı değildir, geometrinin "yanında" kararı kalır."""
    scene.anchor("masa", "desk")
    shoe = scene.item("ayakkabı", "shoe")
    scene.settings.vlm_enabled = True
    rows = scene.run(("desk", DESK, 0.9), ("shoe", Box(155, 130, 185, 170), 0.8))
    assert rows[shoe.id].relation == Relation.next_to
    pipeline.ask_on.assert_not_called()


# --------------------------------------------------------------------------- yerde ve duvar rafında

FLOOR_BAG = Box(155, 130, 185, 170)  # masanın yanında, onunla örtüşmüyor
AWAY = Box(170, 10, 190, 30)         # hiçbir mobilyayla ilişkisi yok


@pytest.fixture
def surfaces(scene, monkeypatch):
    """Yer sorusu açık. `answers`: istem -> yanıt veya karelerin sırasına göre yanıtlar."""
    scene.settings.vlm_enabled = scene.settings.surface_check_enabled = True
    scene.answers = {}

    def ask(image, box, prompt):
        answer = scene.answers.get(prompt)
        return answer.pop(0) if isinstance(answer, list) else answer

    scene.ask = Mock(side_effect=ask)
    monkeypatch.setattr(pipeline, "ask_surface", scene.ask)
    scene.names = lambda: sorted(a.name for a in scene.session.query(Anchor))
    return scene


def test_surface_question_places_items_and_reuses_anchor(surfaces):
    surfaces.anchor("masa", "desk")
    bag, vase, cup = surfaces.item("çanta", "bag"), surfaces.item("vazo", "vase"), surfaces.item("kupa", "cup")
    surfaces.answers = {"bag": "floor", "vase": "wallshelf"}
    detections = [("desk", DESK, 0.9), ("bag", FLOOR_BAG, 0.8), ("vase", AWAY, 0.8), ("cup", ON_DESK, 0.8)]
    prompts = []
    for _ in range(2):
        surfaces.session.query(Sighting).delete()
        surfaces.v.detect.reset_mock()
        rows = surfaces.run(*detections)
        anchors = {a.name: a for a in surfaces.session.query(Anchor)}
        assert {i: (sg.relation, sg.anchor_id) for i, sg in rows.items()} == {
            bag.id: (Relation.on, anchors["Zemin"].id), vase.id: (Relation.on, anchors["Duvar rafı"].id),
            cup.id: (Relation.on, anchors["masa"].id),
        }
        assert rows[bag.id].detail == {"neighbors": ["masa"], "source": "vlm_surface"}
        assert rows[bag.id].confidence == pytest.approx(0.8 * 0.7 * 0.8)
        prompts.append([call.args[1] for call in surfaces.v.detect.call_args_list])
    # İkinci taramada çapalar vardır. YOLOE yine aynı istemlerle çalışır, çapalar çoğalmaz.
    assert prompts[0] == prompts[1] and len(anchors) == 3
    assert (anchors["Zemin"].detector_prompt, anchors["Duvar rafı"].detector_prompt) == ("floor", "wall shelf")
    assert {call.args[2] for call in surfaces.ask.call_args_list} == {"bag", "vase"}  # masadaki kupa sorulmaz


@pytest.mark.parametrize("answer", ["furniture", "hanging", None])
def test_other_answers_keep_geometry(surfaces, answer):
    desk = surfaces.anchor("masa", "desk")
    bag, vase = surfaces.item("çanta", "bag"), surfaces.item("vazo", "vase")
    surfaces.answers = {"bag": answer, "vase": answer}
    rows = surfaces.run(("desk", DESK, 0.9), ("bag", FLOOR_BAG, 0.8), ("vase", AWAY, 0.8))
    assert rows.keys() == {bag.id} and vase.id not in rows
    assert (rows[bag.id].relation, rows[bag.id].anchor_id) == (Relation.next_to, desk.id)
    assert surfaces.names() == ["masa"]


def test_close_up_without_furniture_is_asked_after_unloading_models(surfaces):
    bag = surfaces.item("çanta", "bag")
    surfaces.stack("yığın", "Oblomov")
    surfaces.answers = {"bag": "floor"}
    order = Mock()
    order.attach_mock(surfaces.v.unload, "unload")
    order.attach_mock(surfaces.ask, "ask")
    rows = surfaces.run(("bag", AWAY, 0.8), ("book", DESK, 0.8))
    assert rows.keys() == {bag.id} and [call[0] for call in order.mock_calls] == ["unload", "ask"]
    pipeline.ask_on.assert_not_called()
    pipeline.read_book_spines.assert_not_called()


def test_surface_uses_furniture_with_same_name(surfaces):
    own = surfaces.anchor("duvar RAFI", "floating shelf")
    vase = surfaces.item("vazo", "vase")
    surfaces.answers = {"vase": "wallshelf"}
    rows = surfaces.run(("floating shelf", Box(150, 40, 200, 60), 0.9), ("vase", Box(160, 45, 175, 58), 0.8))
    assert (rows[vase.id].anchor_id, rows[vase.id].detail) == (own.id, {"source": "vlm_surface"})
    assert surfaces.names() == ["duvar RAFI"]


def test_ask_on_no_leads_to_surface_question(surfaces):
    """Masanın önünde yerde duran çanta masa kutusuyla örtüşür. "Masada mı" hayır, "neyin üstünde" yer der."""
    surfaces.anchor("masa", "desk")
    bag = surfaces.item("çanta", "bag")
    pipeline.ask_on.return_value, surfaces.answers = False, {"bag": "floor"}
    rows = surfaces.run(("desk", DESK, 0.9), ("bag", OVER_DESK, 0.8))
    assert rows[bag.id].anchor.name == "Zemin" and pipeline.ask_on.call_count == surfaces.ask.call_count == 1
    pipeline.ask_on.return_value = True
    surfaces.session.query(Sighting).delete()
    assert surfaces.run(("desk", DESK, 0.9), ("bag", OVER_DESK, 0.8))[bag.id].anchor.name == "masa"
    assert surfaces.ask.call_count == 1


@pytest.mark.parametrize("change", [
    lambda s: setattr(s.settings, "surface_check_enabled", False), lambda s: setattr(s.settings, "vlm_enabled", False),
    lambda s: setattr(s.settings, "vlm_budget_seconds", 0), lambda s: setattr(s.obs, "room_id", None),
])
def test_disabled_surface_question_makes_no_request(surfaces, change):
    surfaces.item("çanta", "bag")
    surfaces.answers = {"bag": "floor"}
    change(surfaces)
    assert surfaces.run(("bag", AWAY, 0.8)) == {}
    surfaces.ask.assert_not_called()
    surfaces.v.unload.assert_not_called()
    assert surfaces.names() == []


def test_failed_scan_leaves_no_surface_anchor(surfaces, monkeypatch):
    surfaces.item("çanta", "bag")
    surfaces.answers = {"bag": "floor"}
    surfaces.detections = [Detection("bag", AWAY, 0.8)]
    monkeypatch.setattr(pipeline, "_drop_near_undecided", Mock(side_effect=RuntimeError("hata")))
    with pytest.raises(RuntimeError):
        pipeline.process_observation(surfaces.obs.id)
    assert surfaces.names() == [] and surfaces.obs.status == "failed"


@pytest.mark.parametrize("text, expected", [
    ("**Yes**", True), ("`No`", False), ("*Evet*", True), ("__hayır__.", False), ("** Yes **", True),
    ("**No**, it is behind", False), ("Yes.", True), ("***", None), ("**Maybe**", None), ("", None),
])
def test_parse_answer_ignores_markdown(text, expected):
    assert vlm.parse_answer(text) is expected


# --------------------------------------------------------------------------- kırpma

@pytest.mark.parametrize("box", [
    Box(50, 10, 80, 20), Box(-30, 0, 0, 10), Box(10, 40, 20, 60), Box(5, 5, 5, 20), Box(5.2, 5, 5.9, 20), Box(9, 9, 3, 3),
])
def test_crop_outside_image_is_none(box):
    assert vision.crop(Image.new("RGB", (50, 40)), box) is None


def test_crop_is_clipped_to_image():
    assert vision.crop(Image.new("RGB", (50, 40)), Box(-5, -5, 20, 100)).size == (20, 40)


def test_empty_crops_are_skipped_not_embedded(scene):
    scene.anchor("masa", "desk")
    phone = scene.item("telefon", "phone", unit(0))
    scene.v.embed.side_effect = lambda crops: [unit(0)] * len(crops)
    rows = scene.run(("desk", DESK, 0.9), ("phone", Box(250, 70, 280, 110), 0.95), ("phone", ON_DESK, 0.8))
    assert rows[phone.id].bbox == [20, 70, 50, 110]
    assert [len(call.args[0]) for call in scene.v.embed.call_args_list] == [1]


def test_reference_with_box_outside_image_uses_whole_photo(scene, monkeypatch):
    scene.item("termos", "thermos", None)
    ref = scene.session.query(ItemReference).one()
    ref.image_path = str(scene.path)
    scene.session.commit()
    monkeypatch.setattr(pipeline, "select_reference_box", lambda dets, size: Box(300, 300, 320, 320))
    scene.v.embed.side_effect = lambda crops: [unit(int(crops[0].size == (W, H)))]
    pipeline.embed_reference(ref.id)
    scene.session.expire_all()
    assert list(scene.session.get(ItemReference, ref.id).embedding) == unit(1)


def _add_ref_files(scene, tmp_path, prompts):
    refs = []
    for idx, prompt in enumerate(prompts):
        path = tmp_path / f"ref_{idx}.png"
        Image.new("RGB", (60, 40)).save(path)
        item = Item(name=f"eşya-{idx}", detector_prompt=prompt)
        ref = ItemReference(item=item, image_path=str(path))
        scene.session.add(ref)
        scene.session.flush()
        refs.append((ref.id, path))
    scene.session.commit()
    return refs


def test_embed_references_broken_middle_photo_does_not_block_others_and_fails(scene, tmp_path, caplog):
    ((id1, _), (id2, broken), (id3, _)) = _add_ref_files(scene, tmp_path, ("thermos", "wallet", "cup"))
    broken.write_bytes(b"resim degil")
    calls = 0

    def embed(crops):
        nonlocal calls
        assert len(crops) == 1
        calls += 1
        return [unit(calls)]

    scene.v.embed.side_effect = embed
    with pytest.raises(RuntimeError, match="1 referans gömmesi başarısız"):
        pipeline.embed_references([id1, id2, id3])
    scene.session.expire_all()
    r1, r2, r3 = (scene.session.get(ItemReference, rid) for rid in (id1, id2, id3))
    assert list(r1.embedding) == unit(1) and r1.bbox == [0, 0, 60, 40]
    assert r2.embedding is None and r2.bbox is None
    assert list(r3.embedding) == unit(2) and r3.bbox == [0, 0, 60, 40]
    assert f"referans {id2} gömmesi başarısız" in caplog.text
    scene.v.unload.assert_called_once()


@pytest.mark.parametrize("stage", ["detect", "embed"])
def test_embed_references_silently_skips_reference_deleted_mid_job(scene, tmp_path, stage):
    ((id1, _), (id2, path2), (id3, _)) = _add_ref_files(scene, tmp_path, ("thermos", "wallet", "cup"))
    deleted = False

    def delete_second():
        nonlocal deleted
        if not deleted:
            deleted = True
            scene.session.execute(delete(ItemReference).where(ItemReference.id == id2))
            scene.session.commit()
            if stage == "detect":
                path2.unlink()

    if stage == "detect":
        scene.v.detect.side_effect = lambda image, prompts, **kw: (delete_second(), [])[1]
        scene.v.embed.side_effect = lambda crops: [unit(0)]
    else:
        def embed(crops):
            delete_second()
            return [unit(0)]

        scene.v.embed.side_effect = embed

    pipeline.embed_references([id1, id2, id3])
    scene.session.expire_all()
    assert scene.session.get(ItemReference, id2) is None
    assert scene.session.query(ItemReference).count() == 2
    for rid in (id1, id3):
        saved = scene.session.get(ItemReference, rid)
        assert list(saved.embedding) == unit(0) and saved.bbox == [0, 0, 60, 40]


@pytest.mark.parametrize("stage", ["embed", "second_batch_detect"])
def test_embed_references_propagates_job_timeout_and_keeps_committed_rows(scene, tmp_path, stage):
    count = 3 if stage == "embed" else 17
    refs = _add_ref_files(scene, tmp_path, [f"item{i}" for i in range(count)])
    ids = [rid for rid, _ in refs]

    if stage == "embed":
        calls = 0

        def embed(crops):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise JobTimeoutException("süre doldu")
            return [unit(0)]

        scene.v.embed.side_effect = embed
        committed, untouched = ids[:1], ids[1:]
    else:
        detect_calls = 0

        def detect(image, prompts, **kw):
            nonlocal detect_calls
            detect_calls += 1
            if detect_calls == 17:
                raise JobTimeoutException("süre doldu")
            return [Detection(prompts[0], Box(0, 0, 60, 40), 0.9)]  # boş liste ikinci bir tespit denemesi başlatır

        scene.v.detect.side_effect = detect
        scene.v.embed.side_effect = lambda crops: [unit(0)]
        committed, untouched = ids[:16], ids[16:]

    with pytest.raises(JobTimeoutException, match="süre doldu"):
        pipeline.embed_references(ids)
    scene.session.expire_all()
    for rid in committed:
        saved = scene.session.get(ItemReference, rid)
        assert list(saved.embedding) == unit(0) and saved.bbox == [0, 0, 60, 40]
    for rid in untouched:
        saved = scene.session.get(ItemReference, rid)
        assert saved.embedding is None and saved.bbox is None
    scene.v.unload.assert_called_once()


# --------------------------------------------------------------------------- yineleme, zaman aşımı ve H2+ yalıtımı

@pytest.mark.parametrize("source", [ObservationSource.photo, ObservationSource.video])
def test_done_observation_is_not_processed_again(scene, monkeypatch, caplog, source):
    scene.obs.status, scene.obs.source, scene.obs.image_path = "done", source, None  # ham video silinmiş
    scene.session.commit()
    extract = Mock()
    monkeypatch.setattr(pipeline, "extract_keyframes", extract)
    pipeline.process_observation(scene.obs.id)
    assert scene.obs.status == "done" and scene.obs.error is None
    assert "zaten işlenmiş" in caplog.text
    for call in (extract, pipeline.gpu_lock, scene.v.detect):
        call.assert_not_called()


def test_job_timeout_type_is_shared():
    assert vision.JobTimeoutException is pipeline.JobTimeoutException is vlm.JobTimeoutException is JobTimeoutException


def test_missing_item_scan_reraises_job_timeout(monkeypatch):
    monkeypatch.setattr(vlm, "_chat", Mock(side_effect=JobTimeoutException("süre doldu")))
    with pytest.raises(JobTimeoutException):
        vlm.find_missing_items(Image.new("RGB", (8, 8)), ["pen"], ["desk"])


@pytest.mark.parametrize("target", ["save_evidence_image", "_photo_time"])
def test_pipeline_reraises_job_timeout(scene, monkeypatch, target):
    scene.anchor("masa", "desk")
    scene.item("telefon", "phone")
    scene.detections = [Detection("desk", DESK, 0.9), Detection("phone", ON_DESK, 0.8)]
    monkeypatch.setattr(pipeline, target, Mock(side_effect=JobTimeoutException("süre doldu")))
    with pytest.raises(JobTimeoutException):
        pipeline.process_observation(scene.obs.id)
    assert scene.obs.status == "failed" and scene.session.query(Sighting).count() == 0


def test_raw_video_cleanup_reraises_job_timeout(scene, monkeypatch):
    scene.obs.source = ObservationSource.video
    scene.session.commit()
    scene.settings.video_delete_raw_after_process = True
    monkeypatch.setattr(pipeline, "extract_keyframes", Mock(return_value=[Image.new("RGB", (W, H))]))
    monkeypatch.setattr(pipeline, "_delete_raw_video", Mock(side_effect=JobTimeoutException("süre doldu")))
    with pytest.raises(JobTimeoutException):
        pipeline.process_observation(scene.obs.id)
    assert scene.obs.status == "done"  # kayıtlar kalıcı, yinelenen iş atlanır


@pytest.mark.parametrize("error, status", [(RuntimeError("bozuk ağırlık"), "done"), (JobTimeoutException(), "failed")])
def test_specialist_failure_keeps_base_detections(scene, caplog, error, status):
    scene.anchor("masa", "desk")
    phone = scene.item("telefon", "phone")
    scene.settings.notebook_specialist_weights = "defter.pt"
    scene.detections = [Detection("desk", DESK, 0.9), Detection("phone", ON_DESK, 0.8)]
    scene.v.supplement_weak_frames.side_effect = error
    if status == "failed":
        with pytest.raises(JobTimeoutException):
            pipeline.process_observation(scene.obs.id)
    else:
        pipeline.process_observation(scene.obs.id)
        assert "taban tespitlerle devam" in caplog.text
    assert scene.obs.status == status
    assert [sg.item_id for sg in scene.session.query(Sighting)] == ([phone.id] if status == "done" else [])


class _Yolo:
    """Yalnızca zayıf başvurusu tutulan sahte model: istisna veya liste onu VRAM'de canlı tutmamalı."""
    alive: list = []
    failing = ""

    def __init__(self, weights):
        assert not any(ref() for ref in _Yolo.alive), "önceki uzman modeli hâlâ bellekte"
        _Yolo.alive.append(weakref.ref(self))
        self.weights = weights


@pytest.fixture
def specialists(monkeypatch, tmp_path):
    for name in ("defter.pt", "acik.pt"):
        (tmp_path / name).touch()
    monkeypatch.setattr(_Yolo, "alive", [])
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLOE=_Yolo, YOLO=_Yolo, settings=Mock()))
    monkeypatch.setattr(vision, "_free_cuda", Mock())
    settings = Settings(
        _env_file=None, notebook_specialist_weights=str(tmp_path / "defter.pt"),
        weak_openvocab_weights=str(tmp_path / "acik.pt"),
    )
    monkeypatch.setattr(vision, "get_settings", lambda: settings)
    return Vision()


@pytest.mark.parametrize("error", [RuntimeError("bozuk ağırlık"), ValueError("biçim"), JobTimeoutException("süre")])
def test_failed_specialist_is_isolated_and_released(specialists, monkeypatch, caplog, error):
    def predict(model, image, conf, size):
        if model.weights.endswith("defter.pt"):
            raise type(error)(*error.args)  # parametredeki nesnenin izi modeli canlı tutmasın
        return [Detection("microphone", Box(0, 0, 5, 5), 0.9)]

    monkeypatch.setattr(vision, "_predict_detections", predict)
    monkeypatch.setattr(vision, "_set_classes", Mock(side_effect=lambda model, classes, cache: None))
    base = Detection("desk", Box(0, 0, 9, 9), 0.9)
    dets = [base]
    frames = [(Image.new("RGB", (10, 10)), ["notebook", "microphone"], dets)]
    if isinstance(error, JobTimeoutException):
        with pytest.raises(JobTimeoutException):
            specialists.supplement_weak_frames(frames)
        assert dets == [base] and len(_Yolo.alive) == 1
        return
    with pytest.raises(RuntimeError, match="H2\\+ takviyesi tamamlanamadı"):
        specialists.supplement_weak_frames(frames)
    # Taban tespiti duruyor, bozuk uzman diğerinin sonucunu engellemiyor.
    assert [d.prompt for d in dets] == ["desk", "microphone"]
    assert "Defter uzmanı çalışamadı" in caplog.text and len(_Yolo.alive) == 2
    assert vision._free_cuda.call_count >= 2


# --------------------------------------------------------------------------- gerçek çekim zamanı

def _exif_photo(path, *, original=None, digitized=None, top_original=None, top=None):
    exif = Image.Exif()
    ifd = {tag: value for tag, value in ((36867, original), (36868, digitized)) if value}
    if ifd:
        exif[0x8769] = ifd
    for tag, value in ((36867, top_original), (306, top)):
        if value:
            exif[tag] = value
    Image.new("RGB", (W, H)).save(path, exif=exif)
    return str(path)


LOCAL, OTHER = "2026:07:01 12:30:00", "2025:01:01 00:00:00"


@pytest.mark.parametrize("tags", [
    dict(original=LOCAL, digitized=OTHER, top=OTHER), dict(top_original=LOCAL, top=OTHER),
    dict(digitized=LOCAL, top=OTHER), dict(top=LOCAL), dict(original="0000:00:00 00:00:00", top=LOCAL),
])
def test_photo_time_from_exif_is_naive_utc(tmp_path, tags):
    path = _exif_photo(tmp_path / "a.jpg", **tags)
    assert pipeline._photo_time(path, "Europe/Istanbul") == datetime(2026, 7, 1, 9, 30)
    assert pipeline._photo_time(path, "UTC") == datetime(2026, 7, 1, 12, 30)


def test_capture_time_fallbacks(tmp_path):
    settings = Settings(_env_file=None, timezone="Europe/Istanbul")
    created = datetime(2026, 8, 1, 10, tzinfo=timezone(timedelta(hours=3)))

    def capture(**kwargs):
        obs = SimpleNamespace(id=1, source=ObservationSource.photo, created_at=created, **kwargs)
        return pipeline._capture_time(obs, settings)

    assert capture(image_path=_exif_photo(tmp_path / "a.jpg", original=LOCAL)) == datetime(2026, 7, 1, 9, 30)
    broken = tmp_path / "bozuk.jpg"
    broken.write_bytes(b"resim degil")
    # Üst veri yok, dosya bozuk veya yok, saat sıfırlanmış ya da ileri: gözlemin kayıt zamanı (saat dilimsiz UTC).
    paths = [
        _exif_photo(tmp_path / "b.jpg"), str(broken), str(tmp_path / "yok.jpg"), None,
        _exif_photo(tmp_path / "c.jpg", original="1980:01:01 00:00:00"),
        _exif_photo(tmp_path / "d.jpg", original="2999:01:01 00:00:00"),
    ]
    assert {capture(image_path=path) for path in paths} == {datetime(2026, 8, 1, 7)}

    naive = SimpleNamespace(id=1, source=ObservationSource.photo, created_at=datetime(2026, 8, 1, 7), image_path=None)
    assert pipeline._capture_time(naive, settings) == datetime(2026, 8, 1, 7)
    naive.created_at = None
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    assert abs(pipeline._capture_time(naive, settings) - now) < timedelta(minutes=1)


@pytest.mark.parametrize("payload, expected", [
    ({"format": {"tags": {"creation_time": "2026-07-01T09:30:00.000000Z"}}}, datetime(2026, 7, 1, 9, 30)),
    ({"format": {}, "streams": [{}, {"tags": {"creation_time": "2026-07-01T12:30:00+03:00"}}]},
     datetime(2026, 7, 1, 9, 30)),
    ({"format": {"tags": {"creation_time": "dün"}}}, None),
    ({"format": {}}, None), ([], None), (None, None),
    (FileNotFoundError("ffprobe"), None), (subprocess.TimeoutExpired("ffprobe", 10), None),
])
def test_video_creation_time(tmp_path, monkeypatch, payload, expected):
    path = tmp_path / "oda.mp4"
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout=b"" if payload is None else json.dumps(payload).encode())
               if not isinstance(payload, Exception) else None,
               side_effect=payload if isinstance(payload, Exception) else None)
    monkeypatch.setattr(video.subprocess, "run", run)
    assert video.read_creation_time(path) is None
    run.assert_not_called()  # dosya yoksa ffprobe başlatılmaz
    path.touch()
    assert video.read_creation_time(path) == expected
    assert run.call_args.args[0][0] == "ffprobe" and run.call_args.kwargs["timeout"] == video.FFPROBE_TIMEOUT <= 30


def test_every_photo_sighting_gets_capture_time(scene):
    """Geometri, kitap sırtı (raf ve masa) ve eksik eşya kayıtlarının hepsi çekim zamanını taşır."""
    scene.obs.image_path = _exif_photo(scene.path.with_suffix(".jpg"), original=LOCAL)
    scene.session.commit()
    scene.anchor("masa", "desk")
    scene.anchor("kitaplık", "bookshelf", shelf_levels=1)
    items = [scene.item("telefon", "phone"), scene.item("saat", "watch"), scene.item("Devlet", "book"),
             scene.item("Oblomov", "book")]
    scene.settings.vlm_enabled = scene.settings.vlm_missing_items_enabled = True
    pipeline.read_book_spines.side_effect = lambda *args, orientation, **kwargs: (
        ["Oblomov"] if orientation == "shelf" else ["Devlet"]
    )
    pipeline.find_missing_items.return_value = {"watch": "desk"}
    rows = scene.run(
        ("desk", DESK, 0.9), ("bookshelf", Box(155, 10, 195, 90), 0.9), ("phone", ON_DESK, 0.8),
        ("book", Box(90, 80, 130, 110), 0.8),
    )
    assert set(rows) == {it.id for it in items}
    assert {sg.seen_at.replace(tzinfo=None) for sg in rows.values()} == {datetime(2026, 7, 1, 9, 30)}


# --------------------------------------------------------------------------- video: kareler ve bellek

def _stripes(contrast, size=(W, H)):
    grid = (np.indices((size[1], size[0])).sum(axis=0) // 4 % 2) * contrast
    return Image.fromarray(grid.astype(np.uint8)).convert("RGB")


def test_only_selected_frames_are_opened_full_size(tmp_path, monkeypatch):
    path = tmp_path / "oda.mp4"
    path.touch()

    def run(cmd, **kwargs):
        assert kwargs["timeout"] == video.FFMPEG_TIMEOUT == 120
        target = Path(cmd[-1])
        for i in range(1, 7):
            Image.new("L", (1280, 720), i * 40).save(target.with_name(f"frame_{i:04d}.jpg"))
        return SimpleNamespace(returncode=0, stderr=b"")

    sizes, opened = [], Mock(side_effect=vision.open_image)
    select = video.select_keyframes

    def spy(images, **kwargs):
        sizes.extend(image.size for image in images)
        return select(images, **kwargs)

    monkeypatch.setattr(video.subprocess, "run", run)
    monkeypatch.setattr(video, "select_keyframes", spy)
    monkeypatch.setattr(video, "open_image", opened)
    images = video.extract_keyframes(path, max_frames=2)
    assert len(sizes) == 6 and max(max(size) for size in sizes) <= 480
    assert opened.call_count == len(images) == 2
    # Geçici klasör silindikten sonra da piksel okunabilir: dosya tanıtıcısına bağlı değildir.
    assert all(image.size == (1280, 720) and image.getpixel((5, 5)) for image in images)


@pytest.mark.parametrize("result, message, logged", [
    (subprocess.TimeoutExpired("ffmpeg", 120, stderr=b"takildi"), "zaman aşımı", "takildi"),
    (SimpleNamespace(returncode=1, stderr="moov atom bulunamadı\n".encode()), "çıkarılamadı", "moov atom bulunamadı"),
])
def test_ffmpeg_failure_logs_stderr_and_cleans_up(tmp_path, monkeypatch, caplog, result, message, logged):
    path = tmp_path / "oda.mp4"
    path.touch()
    directories = []

    def run(cmd, **kwargs):
        directories.append(Path(cmd[-1]).parent)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(video.subprocess, "run", run)
    with pytest.raises(RuntimeError, match=message):
        video.extract_keyframes(path)
    assert logged in caplog.text and not directories[0].exists()


def test_stderr_summary_is_short():
    summary = video.stderr_summary(SimpleNamespace(stderr=b"\n".join(b"satir %d" % i for i in range(500)) + b"\xff"))
    assert summary.startswith("satir 495") and len(summary) <= 500
    assert video.stderr_summary(SimpleNamespace()) == "ayrıntı yok"


@pytest.fixture
def clip(scene, monkeypatch):
    """Video gözlemi: kare başına tespitler. Netlik kare sırasıyla artar, son kare en nettir."""
    scene.obs.source = ObservationSource.video
    scene.session.commit()
    scene.settings.vlm_enabled = True

    def play(*frames):
        images = [_stripes(40 + 20 * i) for i in range(len(frames))]
        table = {id(image): [Detection(p, box, conf) for p, box, conf in dets] for image, dets in zip(images, frames)}
        scene.v.detect.side_effect = lambda image, prompts, **kw: [d for d in table[id(image)] if d.prompt in prompts]
        monkeypatch.setattr(pipeline, "extract_keyframes", Mock(return_value=images))
        pipeline.process_observation(scene.obs.id)
        return images, {sg.item_id: sg for sg in scene.session.query(Sighting).filter_by(observation_id=scene.obs.id)}

    scene.play = play
    return scene


@pytest.mark.parametrize("fails", [False, True])
def test_frames_are_extracted_before_gpu_lock(clip, monkeypatch, fails):
    events = []

    @contextmanager
    def lock(**kwargs):
        events.append("kilit")
        yield
        events.append("bırak")

    def extract(*args, **kwargs):
        events.append("kareler")
        if fails:
            raise RuntimeError("video kareleri çıkarılamadı")
        return [Image.new("RGB", (W, H))]

    monkeypatch.setattr(pipeline, "gpu_lock", lock)
    monkeypatch.setattr(pipeline, "extract_keyframes", extract)
    monkeypatch.setattr(pipeline, "read_creation_time", lambda path: events.append("zaman"))
    clip.v.unload.side_effect = lambda: events.append("boşalt")
    if fails:
        with pytest.raises(RuntimeError):
            pipeline.process_observation(clip.obs.id)
        assert events == ["kareler"]
        assert clip.obs.status == "failed" and "çıkarılamadı" in clip.obs.error
    else:
        pipeline.process_observation(clip.obs.id)
        assert events == ["kareler", "zaman", "kilit", "boşalt", "bırak"]


def test_video_sightings_use_creation_time_or_created_at(clip, monkeypatch):
    clip.anchor("masa", "desk")
    phone = clip.item("telefon", "phone")
    clip.obs.created_at = datetime(2026, 8, 1, 7)
    clip.session.commit()
    frame = [("desk", DESK, 0.9), ("phone", ON_DESK, 0.8)]
    for captured, expected in ((datetime(2026, 7, 1, 9), datetime(2026, 7, 1, 9)), (None, datetime(2026, 8, 1, 7))):
        monkeypatch.setattr(pipeline, "read_creation_time", lambda path, value=captured: value)
        clip.obs.status = "queued"
        clip.session.query(Sighting).delete()
        clip.session.commit()
        _, rows = clip.play(frame, frame)
        assert rows[phone.id].seen_at.replace(tzinfo=None) == expected


# --------------------------------------------------------------------------- video: önce oylama, sonra hedefli VLM

def test_video_asks_only_unconfirmed_items_on_two_sharpest_frames(clip):
    desk = clip.anchor("masa", "desk")
    phone, cup = clip.item("telefon", "phone"), clip.item("kupa", "cup")
    pipeline.ask_on.return_value = True
    base = [("desk", DESK, 0.9), ("cup", OVER_DESK, 0.8)]
    sure, unsure = [*base, ("phone", ON_DESK, 0.8)], [*base, ("phone", Box(20, 110, 50, 170), 0.8)]
    order = Mock()
    order.attach_mock(clip.v.unload, "unload")
    order.attach_mock(pipeline.ask_on, "ask")
    images, rows = clip.play(sure, sure, sure, unsure)
    # Telefonu geometri üç karede kesinleştirdi. Kupa yalnızca en net iki karede sorulur, model önceden boşaltılır.
    assert [call[0] for call in order.mock_calls] == ["unload", "ask", "ask"]
    assert [(call.args[0], call.args[2]) for call in pipeline.ask_on.call_args_list] == [
        (images[2], "cup"), (images[3], "cup"),
    ]
    assert {i: (sg.relation, sg.anchor_id) for i, sg in rows.items()} == {
        phone.id: (Relation.on, desk.id), cup.id: (Relation.on, desk.id),
    }
    assert rows[phone.id].detail["video_frames"] == 3 and rows[cup.id].detail["video_frames"] == 2


def test_video_vlm_no_is_not_outvoted_by_unasked_weak_frames(clip):
    clip.anchor("masa", "desk")
    clip.item("kupa", "cup")
    pipeline.ask_on.return_value = False
    frame = [("desk", DESK, 0.9), ("cup", Box(60, 145, 90, 175), 0.8)]  # geometri: zayıf "altında"
    _, rows = clip.play(*[frame] * 5)
    assert pipeline.ask_on.call_count == 2 and rows == {}


@pytest.mark.parametrize("answers, expected", [
    (["floor", "floor"], "Zemin"), (["floor", None], "Zemin"), ([None, "wallshelf"], "Duvar rafı"),
    (["floor", "furniture"], "masa"), (["floor", "wallshelf"], "masa"), ([None, None], "masa"),
])
def test_video_surface_needs_agreeing_frames(clip, surfaces, answers, expected):
    clip.anchor("masa", "desk")
    bag, phone = clip.item("çanta", "bag"), clip.item("telefon", "phone")
    surfaces.answers = {"bag": [*answers]}
    frame = [("desk", DESK, 0.9), ("bag", FLOOR_BAG, 0.8), ("phone", ON_DESK, 0.8)]  # çanta her karede masanın yanında
    images, rows = clip.play(*[frame] * 5)
    assert [(call.args[0], call.args[2]) for call in surfaces.ask.call_args_list] == [
        (images[4], "bag"), (images[3], "bag")]
    assert (rows[bag.id].anchor.name, rows[phone.id].anchor.name) == (expected, "masa")
    assert rows[bag.id].detail["video_frames"] == (5 if expected == "masa" else sum(a is not None for a in answers))


def test_confirmed_items_does_not_mutate_and_needs_strong_winner():
    def sighting(item, relation, **detail):
        return Sighting(item_id=item, anchor_id=1, relation=relation, confidence=0.5, detail=detail)

    frames = [
        [sighting(1, Relation.on), sighting(2, Relation.under), sighting(3, Relation.on), sighting(4, None)],
        [sighting(1, Relation.on), sighting(2, Relation.under), sighting(3, Relation.inside)],
        [sighting(1, Relation.next_to)],
    ]
    assert video.confirmed_items(frames) == {1}
    assert all(sg.detail == {} for frame in frames for sg in frame)


def test_video_reads_spines_only_for_unconfirmed_books(clip):
    """Yığın eşlemesiyle konumu kesinleşen kitaplar için sırt okunmaz."""
    clip.anchor("masa", "desk")
    clip.stack("yığın", "Oblomov", "Devlet")
    known = [("desk", DESK, 0.9), ("book", Box(20, 85, 70, 100), 0.8), ("book", Box(20, 98, 70, 113), 0.8)]
    _, rows = clip.play(known, known, [("desk", DESK, 0.9), ("book", Box(20, 98, 70, 113), 0.8)])
    assert len(rows) == 2 and {sg.relation for sg in rows.values()} == {Relation.on}
    pipeline.read_book_spines.assert_not_called()


def test_video_missing_scan_skips_items_located_in_another_frame(clip):
    desk = clip.anchor("masa", "desk")
    phone, watch = clip.item("telefon", "phone"), clip.item("saat", "watch")
    clip.settings.vlm_enabled, clip.settings.vlm_missing_items_enabled = False, True
    pipeline.find_missing_items.return_value = {"watch": "desk"}
    empty = [("desk", DESK, 0.9)]
    _, rows = clip.play([*empty, ("phone", ON_DESK, 0.8)], empty, empty)
    assert pipeline.find_missing_items.call_count == 3
    assert all(call.args[1:] == (["watch"], ["desk"]) for call in pipeline.find_missing_items.call_args_list)
    assert rows[phone.id].detail["video_frames"] == 1
    assert (rows[watch.id].anchor_id, rows[watch.id].detail["source"]) == (desk.id, "vlm_missing")


def test_missing_scan_ignores_anchor_label_shared_in_room(clip):
    """Odada aynı istemli ikinci masa varsa VLM'in "desk" yanıtı hangi masa olduğunu söylemez."""
    clip.anchor("masa", "desk, table")
    clip.anchor("diğer masa", "desk, bureau")
    clip.item("saat", "watch")
    clip.settings.vlm_missing_items_enabled = True
    clip.play([("table", DESK, 0.9)])
    pipeline.find_missing_items.assert_not_called()


def test_shelf_level_conflict_keeps_shelf():
    def sighting(relation, confidence, **detail):
        return Sighting(item_id=1, anchor_id=1, relation=relation, confidence=confidence, detail=detail)

    best = sighting(Relation.inside, 0.9, shelf_level=2, source="vlm_spine")
    row, = video.consolidate_video_sightings([[sighting(Relation.inside, 0.5, shelf_level=1)], [best], []])
    assert row is best and (row.anchor_id, row.relation) == (1, Relation.inside)
    assert row.detail == {"source": "vlm_spine", "video_frames": 2, "video_total_frames": 3}
    # Çoğunluk varsa kat korunur. Farklı çapalar arasındaki eşitlik yine kayıt üretmez.
    votes = [[sighting(Relation.inside, 0.5, shelf_level=n)] for n in (1, 2, 2)]
    assert video.consolidate_video_sightings(votes)[0].detail["shelf_level"] == 2
    other = sighting(Relation.inside, 0.9, shelf_level=1)
    other.anchor_id = 2
    assert video.consolidate_video_sightings([[sighting(Relation.inside, 0.5, shelf_level=1)], [other]]) == []


# --------------------------------------------------------------------------- OCR

@pytest.mark.parametrize("text, titles", [
    ('["Devlet", "Suç ve', ["Devlet"]),
    ('["Devlet", "Suç ve Ceza"', ["Devlet", "Suç ve Ceza"]),
    ('["Devlet", "Suç ve Ceza",', ["Devlet", "Suç ve Ceza"]),
    (r'["\"Ben\" Kimim", "C:\\", "Yarı \"', ['"Ben" Kimim', "C:\\"]),
    ('["1984 [Ciltli]", "Yarım', ["1984 [Ciltli]"]),
    ('["Yarım', []), ("[", []), ('["Devlet", 4, "Oblomov', []),
])
def test_truncated_title_list_is_recovered(text, titles):
    assert vlm.parse_spine_list(text) == titles


@pytest.mark.parametrize("answers, titles, calls", [
    (['["Devlet", "Suç ve'], ["Devlet"], 1),       # sıcaklık 0: yeniden sormak aynı kesik yanıtı verir
    (['["Yarım', '["Devlet"]'], ["Devlet"], 2),
    ([None, '["Devlet"]'], ["Devlet"], 2),
    (["[]"], [], 1),
])
def test_spine_retry_only_without_titles(monkeypatch, answers, titles, calls):
    chat = Mock(side_effect=answers)
    monkeypatch.setattr(vlm, "_chat", chat)
    assert vlm.read_book_spines(Image.new("RGB", (20, 20)), Box(0, 0, 20, 20), ["Devlet"], pad_frac=0) == titles
    assert chat.call_count == calls


@pytest.mark.parametrize("width, height, count", [
    (752, 292, 1),   # oran > 2.5 ama genişlik <= MAX_SIDE: küçültülmediği için bölünmez
    (1024, 200, 1),  # sınır: tam MAX_SIDE genişliğinde de bölünmez
    (1200, 500, 1),  # geniş ama oran <= 2.5: bölünmez
    (1200, 400, 2),  # geniş ve 2.5 < oran <= 5.0: 2 örtüşen parça
    (1500, 300, 2),  # sınır: oran tam 5.0 -> 2 parça
    (1600, 300, 3),  # geniş ve oran > 5.0: 3 örtüşen parça
    (2400, 400, 3),
])
def test_wide_strip_is_split_with_overlap(width, height, count):
    columns = np.tile(np.arange(width, dtype=np.uint16), (height, 1))
    parts = vlm.split_wide_strip(Image.fromarray(columns))
    assert len(parts) == count and all(part.height == height for part in parts)
    spans = [(int(np.asarray(part)[0, 0]), int(np.asarray(part)[0, -1])) for part in parts]
    assert spans[0][0] == 0 and spans[-1][1] == width - 1
    for (_, right), (left, _) in zip(spans, spans[1:]):
        assert 0.14 <= (right - left + 1) / parts[0].width <= 0.21


def test_wide_shelf_titles_are_merged_in_order(monkeypatch):
    chat = Mock(side_effect=['["Oblomov", "Suç ve Ceza"]', '["SUÇ VE CEZA", "Devlet"]', '["Devlet", "Nutuk"]'])
    monkeypatch.setattr(vlm, "_chat", chat)
    image, box = Image.new("RGB", (1600, 300)), Box(0, 0, 1600, 300)
    titles = vlm.read_book_spines(image, box, ["Devlet"], orientation="shelf", pad_frac=0)
    assert titles == ["Oblomov", "Suç ve Ceza", "Devlet", "Nutuk"] and chat.call_count == 3
    # Genişliği MAX_SIDE içinde kalan raf şeridi oranı > 2.5 olsa da bölünmez.
    small, small_box = Image.new("RGB", (752, 292)), Box(0, 0, 752, 292)
    chat.reset_mock(side_effect=True)
    chat.side_effect = ['["Olasılıksız"]']
    assert vlm.read_book_spines(small, small_box, ["Olasılıksız"], orientation="shelf", pad_frac=0) == ["Olasılıksız"]
    assert chat.call_count == 1
    # Masadaki yığın bölünmez.
    chat.reset_mock(side_effect=True)
    chat.side_effect = ['["Devlet"]']
    assert vlm.read_book_spines(image, box, ["Devlet"], pad_frac=0) == ["Devlet"]
    assert chat.call_count == 1


def _vertical_spines():
    y, x = np.indices((48, 96))
    return Image.fromarray((180 * ((x // 16) % 2) + y).astype(np.uint8))


@pytest.mark.parametrize("reverse", [False, True])
def test_vertical_spines_can_be_read_in_both_directions(monkeypatch, reverse):
    chat = Mock(return_value='["Devlet"]')
    monkeypatch.setattr(vlm, "_chat", chat)
    image, box = _vertical_spines(), Box(0, 0, 96, 48)
    assert vlm.has_vertical_spines(image, box, 0)
    vlm.read_book_spines(image, box, ["Devlet"], orientation="shelf", pad_frac=0, reverse=reverse)
    encoded, prompt = chat.call_args.args[:2]
    assert "Devlet" not in prompt  # açık OCR: katalog VLM'e gitmez
    with Image.open(io.BytesIO(base64.b64decode(encoded))) as sent:
        assert sent.size == (48, 96)
        top, bottom = sent.getpixel((24, 8))[0], sent.getpixel((24, 88))[0]
    assert (top < bottom) if reverse else (top > bottom)  # sağdaki açık şerit: tersine dönüşte üstte


def test_reverse_reading_skips_horizontal_spines(monkeypatch):
    chat = Mock()
    monkeypatch.setattr(vlm, "_chat", chat)
    image, box = _vertical_spines().rotate(90, expand=True), Box(0, 0, 48, 96)
    assert not vlm.has_vertical_spines(image, box, 0)
    assert vlm.read_book_spines(image, box, ["Devlet"], orientation="shelf", pad_frac=0, reverse=True) == []
    chat.assert_not_called()


@pytest.mark.parametrize("vertical, answers, expected, calls", [
    (True, [["Devlet"]], [1], 1), (True, [["TELVED"], ["Devlet"]], [1], 2), (True, [[], ["Devlet"]], [1], 2),
    (True, [[], []], [], 2), (False, [["Tanınmayan"]], [], 1),
])
def test_second_direction_only_without_catalog_match(monkeypatch, vertical, answers, expected, calls):
    read = Mock(side_effect=answers)
    monkeypatch.setattr(pipeline, "read_book_spines", read)
    image = _vertical_spines() if vertical else Image.new("RGB", (96, 48))
    assert pipeline._match_shelf_titles(image, Box(0, 0, 96, 48), ["Devlet"], [(1, ["Devlet"])]) == expected
    assert [call.kwargs.get("reverse", False) for call in read.call_args_list] == [False, True][:calls]


# --------------------------------------------------------------------------- Whisper

@pytest.fixture
def whisper(tmp_path, monkeypatch):
    path = tmp_path / "ses.wav"
    path.write_bytes(b"ses")
    settings = Settings(_env_file=None, whisper_download_root=str(tmp_path / "whisper"))
    events = []

    @contextmanager
    def lock():
        events.append("kilit")
        try:
            yield
        finally:
            events.append("bırak")

    class Model:
        broken: dict = {}

        def __init__(self, name, *, device, compute_type, **kwargs):
            events.append((device, compute_type))
            self.device = device

        def transcribe(self, audio, **kwargs):
            if self.device in self.broken:
                raise self.broken[self.device]
            return iter([SimpleNamespace(text=" Termosum nerede? ")]), None

    monkeypatch.setitem(sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=Model))
    monkeypatch.setattr(speech, "_decode_audio", Mock(return_value=np.ones(4, dtype=np.float32)))
    monkeypatch.setattr(speech, "get_settings", lambda: settings)
    monkeypatch.setattr(speech, "gpu_lock", lock)
    monkeypatch.setattr(speech, "unload_ollama_if_loaded", lambda url: events.append("ollama"))
    monkeypatch.setattr(speech, "_preload_cuda_libs", lambda: None)
    monkeypatch.setattr(speech, "_free_cuda", lambda: events.append("temizle"))
    monkeypatch.setattr(speech, "_cuda_available", lambda: True)
    monkeypatch.setattr(Model, "broken", {})
    return SimpleNamespace(path=str(path), settings=settings, events=events, model=Model)


@pytest.mark.parametrize("device, available", [("auto", False), ("cpu", True)])
def test_whisper_cpu_never_blocks_gpu(whisper, monkeypatch, device, available):
    whisper.settings.whisper_device = device
    monkeypatch.setattr(speech, "_cuda_available", lambda: available)
    assert speech.transcribe_audio(whisper.path) == "Termosum nerede?"
    assert whisper.events[0][0] == "cpu" and not {"kilit", "ollama"} & {e for e in whisper.events if isinstance(e, str)}


@pytest.mark.parametrize("error", [ValueError("int8_float16 desteklenmiyor"), RuntimeError("CUDA")])
def test_whisper_cuda_error_falls_back_to_cpu_int8(whisper, caplog, error):
    whisper.model.broken = {"cuda": error}
    assert speech.transcribe_audio(whisper.path) == "Termosum nerede?"
    events = whisper.events
    assert events[:2] == ["kilit", "ollama"]
    # CUDA modeli, CPU modeli yüklenmeden önce bellekten çıkar.
    assert events.index("temizle") < events.index(("cpu", "int8"))
    assert type(error).__name__ in caplog.text


@pytest.mark.parametrize("error", [ValueError("biçim"), JobTimeoutException("süre")])
def test_whisper_errors_that_must_not_fall_back(whisper, error):
    if isinstance(error, ValueError):
        whisper.settings.whisper_device = "cuda"  # kullanıcı özellikle CUDA istedi
    whisper.model.broken = {"cuda": error}
    with pytest.raises(type(error)):
        speech.transcribe_audio(whisper.path)
    assert whisper.events[-1] == "bırak" and ("cpu", "int8") not in whisper.events


@pytest.mark.parametrize("result, message", [
    (SimpleNamespace(returncode=1, stderr=b"Invalid data"), "^ses dosyası çözülemedi$"),
    (subprocess.TimeoutExpired("ffmpeg", 60, stderr=b"Invalid data"), "zaman aşımı"),
])
def test_audio_decode_timeout_and_stderr(monkeypatch, caplog, result, message):
    run = Mock(side_effect=[result])
    monkeypatch.setattr(speech.subprocess, "run", run)
    with pytest.raises(RuntimeError, match=message):
        speech._decode_audio("bozuk.wav")
    assert run.call_args.kwargs["timeout"] == speech.DECODE_TIMEOUT > 0
    assert "Invalid data" in caplog.text


# --------------------------------------------------------------------------- ölçüm araçları

@pytest.fixture
def measured_item(tmp_path, monkeypatch):
    """Referansta en güvenli kutu küçük ve kenarda. Üretimdeki puanlama ortadaki büyük kutuyu seçer."""
    for name in ("termos/referans/r.png", "termos/pozitif/p.png", "harici/h.png"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (400, 400)).save(path)
    v = Mock()
    v.detect.side_effect = lambda image, prompts, imgsz=None: [
        Detection("thermos", Box(0, 0, 20, 20), 0.6), Detection("thermos", Box(100, 60, 300, 340), 0.55),
    ]
    v.embed.side_effect = lambda crops: [[1.0, 0.0]] * len(crops)
    model = Mock(return_value=v)
    monkeypatch.setattr(degerlendir_esya.vis_mod, "Vision", model)
    monkeypatch.setattr(degerlendir_esya, "unload_ollama_if_loaded", Mock())
    return SimpleNamespace(root=tmp_path, folder=tmp_path / "termos", neg=tmp_path / "harici", v=v, model=model)


@pytest.mark.parametrize("detect_imgsz", [480, 640, 1280])
def test_item_evaluation_selects_reference_like_production(measured_item, monkeypatch, detect_imgsz):
    settings = Settings(_env_file=None, detect_imgsz=detect_imgsz)
    monkeypatch.setattr(degerlendir_esya, "get_settings", lambda: settings)
    report = degerlendir_esya.evaluate_item(measured_item.folder, ["thermos"], [measured_item.neg], draw=False)
    assert measured_item.v.detect.call_args_list[0].kwargs == {"imgsz": min(640, detect_imgsz)}
    assert report["referanslar"][0]["kirpma_boyutu"] == [200, 280]
    assert report["referanslar"][0]["guven"] == 0.55


def test_item_evaluation_retries_reference_at_full_size(measured_item, monkeypatch):
    settings = Settings(_env_file=None, detect_imgsz=1280)
    monkeypatch.setattr(degerlendir_esya, "get_settings", lambda: settings)
    measured_item.v.detect.side_effect = lambda image, prompts, imgsz=None: (
        [] if imgsz == 640 else [Detection("thermos", Box(100, 60, 300, 340), 0.55)]
    )
    report = degerlendir_esya.evaluate_item(measured_item.folder, ["thermos"], draw=False)
    assert [call.kwargs.get("imgsz") for call in measured_item.v.detect.call_args_list[:2]] == [640, 1280]
    assert report["referanslar"][0]["kirpma_boyutu"] == [200, 280]


def test_guard_holdout_dir(tmp_path, monkeypatch):
    nested = tmp_path / "test1" / "alt" / "daha_alt"
    nested.mkdir(parents=True)
    kesfet.guard_holdout_dir(nested)
    (tmp_path / "test1" / "_DOKUNMA.txt").touch()
    for path in (tmp_path / "test1", nested, str(nested), tmp_path / "ornek" / ".." / "test1"):
        with pytest.raises(ValueError, match="dokunulmamış test seti"):
            kesfet.guard_holdout_dir(path)
    monkeypatch.chdir(nested)
    with pytest.raises(ValueError, match="_DOKUNMA.txt"):
        kesfet.guard_holdout_dir(Path("."))
    kesfet.guard_holdout_dir(tmp_path)  # işaretli klasörün kardeşleri ve üstü serbest


@pytest.mark.parametrize("marked, target, negatives", [
    ("termos", "termos", []), (".", "termos", []), ("termos/pozitif", "termos", []),
    ("harici", "termos", ["harici"]), ("yasak", "termos", ["harici", "yasak/alt"]),
])
def test_item_evaluation_refuses_holdout_before_loading(measured_item, monkeypatch, marked, target, negatives):
    (measured_item.root / marked).mkdir(exist_ok=True)
    (measured_item.root / marked / "_DOKUNMA.txt").touch()
    opened = Mock(side_effect=AssertionError("fotoğraf açılmamalı"))
    monkeypatch.setattr(degerlendir_esya, "_open", opened)
    with pytest.raises(ValueError, match="dokunulmamış test seti"):
        degerlendir_esya.evaluate_item(
            measured_item.root / target, ["thermos"], [measured_item.root / name for name in negatives],
        )
    measured_item.model.assert_not_called()
    opened.assert_not_called()
    assert not (measured_item.folder / "esya_gorsel").exists()


@pytest.fixture
def discovery(tmp_path, monkeypatch):
    v = Mock()
    v.detect.side_effect = lambda image, prompts, **kwargs: (
        [Detection("desk", DESK, 0.9), Detection("laptop", ON_DESK, 0.8)] if "desk" in prompts else []
    )
    v.depth_map.return_value = None
    model = Mock(return_value=v)
    monkeypatch.setattr(vision, "Vision", model)
    monkeypatch.setattr(gpulock, "unload_ollama_if_loaded", Mock())
    monkeypatch.setattr(config, "get_settings", lambda: Settings(_env_file=None))
    for name in ("a.png", "c.png"):
        Image.new("RGB", (W, H)).save(tmp_path / name)
    return SimpleNamespace(folder=tmp_path, v=v, model=model)


@pytest.mark.parametrize("marked", ["", ".."])
def test_discovery_refuses_holdout_before_loading(discovery, marked):
    folder = discovery.folder / "alt"
    folder.mkdir()
    (folder / marked / "_DOKUNMA.txt").touch()
    with pytest.raises(ValueError, match="dokunulmamış test seti"):
        kesfet.scan_folder(folder)
    discovery.model.assert_not_called()
    assert not (folder / "kesif_ozet.json").exists()


@pytest.mark.parametrize("room_mode", [False, True])
def test_discovery_skips_broken_photo(discovery, caplog, room_mode):
    (discovery.folder / "b.jpg").write_bytes(b"resim degil")
    report = kesfet.scan_folder(discovery.folder, room_mode=room_mode, draw_all=True)
    assert [r["foto"] for r in report["kayitlar"]] == ["a.png", "c.png"]
    assert report["ozet"]["toplam_foto"] == 2 and report["atlananlar"] == ["b.jpg"]
    assert "b.jpg taranamadı" in caplog.text
    assert json.loads((discovery.folder / "kesif_ozet.json").read_text(encoding="utf-8")) == report
    assert sorted(p.name for p in (discovery.folder / "kesif_gorsel").iterdir()) == ["a_kesif.jpg", "c_kesif.jpg"]
    discovery.v.unload.assert_called_once()


@pytest.mark.parametrize("error", [JobTimeoutException("süre"), KeyboardInterrupt()])
def test_discovery_stops_on_timeout_or_interrupt(discovery, error):
    discovery.v.detect.side_effect = error
    with pytest.raises(type(error)):
        kesfet.scan_folder(discovery.folder)
    discovery.v.unload.assert_called_once()


def test_discovery_uses_same_shelf_desk_rule():
    anchors = {"bookshelf": Box(0, 10, 200, 190), "desk": rect(0, 100, 200, 190)}
    cup, vase = rect(60, 120, 90, 160), rect(20, 20, 40, 60)
    assert kesfet._room_location(vase, anchors, SLOPED, True) == ("bookshelf", "inside", None)
    assert kesfet._room_location(cup, anchors, SLOPED, True) == (None, None, "desk")
    assert kesfet._room_location(cup, anchors, None, True) == ("bookshelf", "inside", None)


def test_shelf_evaluation_uses_fallback_without_depth(tmp_path, monkeypatch):
    path = tmp_path / "raf.png"
    Image.new("RGB", (W, H)).save(path)
    v = Mock()
    v.detect.return_value = [Detection("shelf", Box(0, 0, 150, 190), 0.9)]
    fallback = Mock(return_value=(Box(0, 0, 150, 190), []))
    monkeypatch.setattr(degerlendir_kitaplik, "select_shelf_with_fallback", fallback)
    degerlendir_kitaplik._regions(v, path, {"tur": "kitaplik", "raf_sayisi": 2})
    assert fallback.call_args.kwargs == {"depth": None}
    v.depth_map.assert_not_called()


def test_shelf_evaluation_tries_second_direction_like_worker(monkeypatch):
    read = Mock(side_effect=[["TELVED"], ["Devlet"]])
    monkeypatch.setattr(degerlendir_kitaplik, "read_book_spines", read)
    case = {"tur": "kitaplik", "raf_sayisi": 1, "raflar": {"1": ["Devlet"]}}
    row = degerlendir_kitaplik._measure(_vertical_spines(), case, [(1, Box(0, 0, 96, 48))], [(0, ["Devlet"])])
    assert row["tp"] == 1 and row["bolgeler"][0]["okunan"] == ["Devlet"]
    assert [call.kwargs.get("reverse", False) for call in read.call_args_list] == [False, True]


# --------------------------------------------------------------------------- betikler

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _script(name):
    spec = importlib.util.spec_from_file_location(f"visroom_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def demo(monkeypatch, tmp_path):
    """deneme.py: gerçek istemci, sahte sunucu ve ileri sarılan saat."""
    module = _script("deneme")
    clock = SimpleNamespace(now=0.0)
    clock.sleep = lambda seconds: setattr(clock, "now", clock.now + seconds)
    monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=clock.sleep))
    requests, replies = [], {}

    def handler(request):
        key = (request.method, request.url.path)
        requests.append(key)
        status, body = replies.get(key, (200, []))
        return httpx.Response(status, json=body)

    client = httpx.Client
    monkeypatch.setattr(module.httpx, "Client", lambda **kwargs: client(
        base_url=kwargs["base_url"], transport=httpx.MockTransport(handler),
    ))
    replies[("GET", "/rooms")] = (200, [{"id": 4, "name": module.ROOM}])
    replies[("POST", "/observations")] = (200, {"id": 9, "status": "queued", "error": None})
    replies[("GET", "/observations/9")] = (200, {"id": 9, "status": "done", "error": None})
    replies[("GET", "/observations/9/sightings")] = (
        200, [{"item": "cüzdan", "text": "masa üstünde", "confidence": 0.8}],
    )
    for name in ("b.webp", "a.webp", "not.txt"):
        (tmp_path / name).touch()
    return SimpleNamespace(module=module, clock=clock, requests=requests, replies=replies, folder=tmp_path)


def test_demo_expands_globs_and_prints_results(demo, capsys):
    demo.module.main([str(demo.folder / "*.webp"), str(demo.folder / "a.webp")])
    out = capsys.readouterr().out
    assert out.index("a.webp") < out.index("b.webp") and "not.txt" not in out
    assert demo.requests.count(("POST", "/observations")) == 2  # aynı dosya iki kez yüklenmez
    assert "masa üstünde" in out


def test_demo_literal_name_with_brackets_and_missing_file(demo):
    literal = demo.folder / "oda[1].webp"
    literal.touch()
    assert demo.module.expand_paths([str(literal)]) == [str(literal)]
    with pytest.raises(SystemExit, match="dosya bulunamadı"):
        demo.module.main([str(demo.folder / "yok*.webp")])
    assert demo.requests == []


def test_demo_polling_has_a_deadline(demo):
    demo.replies[("GET", "/observations/9")] = (200, {"id": 9, "status": "queued", "error": None})
    with pytest.raises(SystemExit, match="Worker çalışıyor mu"):
        demo.module.main([str(demo.folder / "a.webp")])
    assert demo.module.POLL_TIMEOUT <= demo.clock.now <= demo.module.POLL_TIMEOUT + demo.module.POLL_INTERVAL


@pytest.mark.parametrize("key", [
    ("GET", "/rooms"), ("POST", "/observations"), ("GET", "/observations/9"), ("GET", "/observations/9/sightings"),
])
def test_demo_reports_http_errors(demo, key):
    demo.replies[key] = (422, {"detail": "oda yok"})
    with pytest.raises(SystemExit, match=f"HATA: {key[0]} .*422.*oda yok"):
        demo.module.main([str(demo.folder / "a.webp")])


@pytest.mark.parametrize("path", ["/rooms", "/rooms/5/anchors", "/items"])
def test_demo_setup_checks_every_response(demo, path):
    demo.replies[("GET", "/rooms")] = (200, [])
    demo.replies[("POST", "/rooms")] = (200, {"id": 5})
    demo.replies[("POST", path)] = (500, {"detail": "kayıt hatası"})
    with pytest.raises(SystemExit, match="500.*kayıt hatası"):
        demo.module.main([])


def test_ask_script_timeout_and_errors(monkeypatch, capsys):
    module = _script("sor")
    request = httpx.Request("POST", "http://localhost:8000/ask")
    post = Mock(return_value=httpx.Response(200, json={"answer": "Masada.", "facts": None}, request=request))
    monkeypatch.setattr(module.httpx, "post", post)
    module.main(["Termosum nerede?"])
    assert post.call_args.kwargs["timeout"] >= 190 and post.call_args.kwargs["json"] == {"question": "Termosum nerede?"}
    assert "CEVAP: Masada." in capsys.readouterr().out
    post.return_value = httpx.Response(503, json={"detail": "LLM kapalı"}, request=request)
    with pytest.raises(SystemExit, match="503.*LLM kapalı"):
        module.main(["Termosum nerede?"])
    post.side_effect = httpx.ReadTimeout("yavaş")
    with pytest.raises(SystemExit, match="210 sn"):
        module.main(["Termosum nerede?"])
    post.side_effect = httpx.ConnectError("kapalı")
    with pytest.raises(SystemExit, match="ulaşılamadı"):
        module.main(["Termosum nerede?"])


@pytest.fixture(autouse=True)
def _capture_info(caplog):
    caplog.set_level(logging.INFO)

"""TV ünitesini televizyonun altındaki mobilyadan bulma. Kutular ölçülen salon fotoğraflarının oranlarındadır."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from app.models import Anchor, Item, Observation, Room, Sighting
from app.spatial import Box, furniture_under_tv, stands_before, stands_on
from app.worker import pipeline
from app.worker.vision import (
    CHAIR_CONFIDENCE, DESK_SIGNS, TV_RIVAL_CONFIDENCE, Detection, find_tv_stand, with_tv_stand,
)

TV = Box(120, 280, 550, 534)
UNIT = Box(54, 529, 589, 737)
IMAGE = Image.new("RGB", (960, 1280))


@pytest.mark.parametrize("box, expected", [
    (UNIT, [0]),
    (Box(0, 480, 960, 900), [0]),  # yakın çekim: televizyonun ayakları ünitenin içine taşar
    (Box(54, 300, 589, 737), []),  # televizyonu da kapsayan duvar paneli
    (Box(54, 700, 589, 900), []),  # arada boşluk var
    (Box(400, 529, 900, 737), []),  # yandaki konsol televizyonu taşımıyor
    (Box(200, 529, 420, 737), []),  # öndeki tabure daha dar
    (Box(54, 529, 589, 545), []),  # yalnızca ince bir raf
])
def test_furniture_must_carry_the_tv(box, expected):
    assert furniture_under_tv(TV, [box]) == expected


def test_empty_tv_box_matches_nothing():
    assert furniture_under_tv(Box(5, 5, 5, 5), [UNIT]) == []


def test_signs_of_a_desk():
    assert stands_on(Box(300, 500, 380, 540), UNIT)
    assert not stands_on(Box(700, 553, 826, 598), UNIT)  # başka mobilyanın üstünde
    assert stands_before(Box(250, 640, 420, 930), UNIT)
    assert not stands_before(Box(250, 560, 420, 700), UNIT)  # ünitenin içindeki nesne önünde durmaz
    assert not stands_before(Box(600, 640, 800, 930), UNIT)


def _vision(*dets):
    calls = []

    def detect(image, prompts, *, imgsz=None):
        calls.append((set(prompts), imgsz))
        return [d for d in dets if d.prompt in prompts]

    return SimpleNamespace(detect=detect, calls=calls)


def test_stand_takes_own_label_and_tv_confidence():
    v = _vision(Detection("tv", TV, .89), Detection("shelf", UNIT, .30), Detection("desk", Box(50, 530, 580, 700), .26))
    found = find_tv_stand(v, IMAGE, "tv cabinet")
    assert (found.prompt, found.box, found.conf) == ("tv cabinet", UNIT, .89)
    assert [imgsz for _, imgsz in v.calls] == [640]


def test_large_photo_is_measured_small_and_returned_in_its_own_size():
    mask = np.zeros((1280, 960), dtype=bool)
    mask[529:737, 54:589] = True
    v = _vision(Detection("tv", TV, .89), Detection("shelf", replace(UNIT, mask=mask), .30))
    sizes = []
    detect = v.detect
    v.detect = lambda image, prompts, *, imgsz=None: sizes.append(image.size) or detect(image, prompts, imgsz=imgsz)
    box = find_tv_stand(v, Image.new("RGB", (1920, 2560)), "tv stand").box
    assert sizes == [(960, 1280)]
    assert (box.x1, box.y1, box.x2, box.y2) == (108, 1058, 1178, 1474)
    assert box.mask.shape == (2560, 1920) and box.mask[1060:1470, 110:1176].all()
    assert box.mask.sum() == 4 * mask.sum()


@pytest.mark.parametrize("extra", [
    Detection("keyboard", Box(250, 520, 400, 560), DESK_SIGNS["keyboard"]),
    Detection("mouse", Box(420, 530, 450, 560), DESK_SIGNS["mouse"]),
    Detection("chair", Box(230, 600, 430, 930), CHAIR_CONFIDENCE),
])
def test_computer_desk_is_not_a_tv_stand(extra):
    assert find_tv_stand(_vision(Detection("tv", TV, .9), Detection("desk", UNIT, .44), extra), IMAGE, "tv stand") is None


@pytest.mark.parametrize("extra", [
    Detection("mouse", Box(101, 539, 135, 567), .32),  # uzaktaki kumanda fareye benziyor
    Detection("keyboard", Box(706, 553, 826, 598), .60),  # yandaki sehpada
    Detection("chair", Box(250, 600, 420, 930), CHAIR_CONFIDENCE - .01),
])
def test_weak_or_distant_signs_do_not_reject_the_stand(extra):
    assert find_tv_stand(_vision(Detection("tv", TV, .89), Detection("shelf", UNIT, .3), extra), IMAGE, "tv stand")


@pytest.mark.parametrize("dets", [
    [Detection("shelf", UNIT, .9)],
    [Detection("tv", TV, .39), Detection("shelf", UNIT, .9)],
    [Detection("tv", Box(120, 280, 200, 330), .9), Detection("shelf", Box(100, 330, 220, 400), .9)],
    [Detection("tv", TV, .9)],
])
def test_no_stand_without_a_clear_tv_and_furniture(dets):
    assert find_tv_stand(_vision(*dets), IMAGE, "tv stand") is None


def test_second_screen_is_used_when_the_first_has_no_furniture():
    wall = Detection("tv", Box(700, 100, 900, 220), .95)
    assert find_tv_stand(_vision(wall, Detection("tv", TV, .6), Detection("cabinet", UNIT, .4)), IMAGE, "tv stand").conf == .6


def test_stand_replaces_weak_names_but_not_a_real_desk():
    stand = Detection("tv stand", UNIT, .89)
    weak = Detection("cabinet", Box(50, 525, 590, 740), .41)
    own = Detection("tv stand", Box(0, 0, 90, 90), .3)
    cup = Detection("cup", Box(50, 525, 590, 740), .9)
    far = Detection("cabinet", Box(700, 500, 900, 740), .9)
    dets = [weak, own, cup, far]
    # Eşyalara ve başka yerdeki mobilyalara dokunulmaz.
    assert with_tv_stand(dets, stand, {"tv stand"}, {"cabinet", "desk"}) == [cup, far, stand]
    desk = Detection("desk", UNIT, TV_RIVAL_CONFIDENCE)
    assert with_tv_stand([desk], stand, {"tv stand"}, {"desk"}) == [desk]
    assert with_tv_stand(dets, None, {"tv stand"}, {"cabinet"}) is dets


@pytest.fixture
def salon(db_session, tmp_path, monkeypatch):
    path = tmp_path / "salon.jpg"
    IMAGE.save(path)
    room = Room(name="salon")
    db_session.add(room)
    db_session.flush()
    console = Anchor(room_id=room.id, name="konsol", detector_prompt="nightstand, dresser, cabinet")
    remote = Item(name="kumanda", detector_prompt="remote control", aliases=[])
    obs = Observation(room_id=room.id, source="photo", status="queued", image_path=str(path))
    db_session.add_all([console, remote, obs])
    db_session.commit()
    s = pipeline.get_settings()
    for name in ("vlm_enabled", "vlm_missing_items_enabled"):
        monkeypatch.setattr(s, name, False)
    monkeypatch.setattr(s, "notebook_specialist_weights", "")
    monkeypatch.setattr(s, "weak_openvocab_weights", "")
    monkeypatch.setattr(s, "media_dir", str(tmp_path))
    dets = [
        Detection("remote control", Box(101, 500, 135, 540), .71), Detection("cabinet", Box(50, 525, 590, 740), .41),
        Detection("tv", TV, .89), Detection("shelf", UNIT, .30),
    ]
    v = _vision(*dets)
    v.unload_detector = v.unload_depth = v.unload = lambda: None
    v.depth_map = lambda image: None
    monkeypatch.setattr(pipeline, "vision", lambda: v)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", lambda url: None)
    return SimpleNamespace(db=db_session, room=room, obs=obs, v=v, console=console)


def _add_stand(salon, name="tv ünitesi", prompt="tv stand, tv cabinet"):
    anchor = Anchor(room_id=salon.room.id, name=name, detector_prompt=prompt)
    salon.db.add(anchor)
    salon.db.commit()
    return anchor


def test_scan_places_the_remote_on_the_tv_stand(salon):
    stand = _add_stand(salon)
    pipeline._process(salon.db, salon.obs)
    salon.db.commit()
    row = salon.db.query(Sighting).one()
    assert (row.anchor_id, row.relation.value) == (stand.id, "on")


def test_room_without_a_tv_stand_only_rechecks_registered_furniture(salon):
    pipeline._process(salon.db, salon.obs)
    assert all("tv" not in prompts for prompts, _ in salon.v.calls)
    assert [size for _, size in salon.v.calls] == [None, None, 640]
    assert salon.v.calls[-1][0] == {"nightstand", "dresser", "cabinet", "carpet", "rug"}


def test_two_tv_stands_are_ambiguous(salon):
    _add_stand(salon)
    _add_stand(salon, "ikinci ünite", "tv stand")
    pipeline._process(salon.db, salon.obs)
    assert all("tv" not in prompts for prompts, _ in salon.v.calls)


@pytest.mark.parametrize("known_in, conf, saved", [
    ("other", .49, False), ("other", .50, True), ("same", .21, True), (None, .21, True),
])
def test_weak_match_does_not_move_an_unreferenced_item_between_rooms(salon, known_in, conf, saved):
    """Yurttaki kulaklık, salondaki siyah bir çanta 0,29 ile "headphones" bulundu diye salona taşınmasın."""
    stand = _add_stand(salon)
    item = Item(name="kulaklık", detector_prompt="headphones", aliases=[])
    dorm = Room(name="yurt")
    salon.db.add_all([item, dorm])
    salon.db.flush()
    desk = Anchor(room_id=dorm.id, name="masa", detector_prompt="desk")
    salon.db.add(desk)
    salon.db.flush()
    if known_in:
        room, anchor = (dorm, desk) if known_in == "other" else (salon.room, stand)
        old = Observation(room_id=room.id, source="photo", status="done")
        salon.db.add(old)
        salon.db.flush()
        salon.db.add(Sighting(item_id=item.id, observation_id=old.id, anchor_id=anchor.id, relation="on", detail={}))
    salon.db.commit()
    detect = salon.v.detect
    salon.v.detect = lambda image, prompts, *, imgsz=None: detect(image, prompts, imgsz=imgsz) + (
        [Detection("headphones", Box(300, 500, 360, 540), conf)] if "headphones" in prompts else [])
    pipeline._process(salon.db, salon.obs)
    salon.db.commit()
    rows = salon.db.query(Sighting).filter_by(observation_id=salon.obs.id, item_id=item.id).all()
    assert bool(rows) is saved

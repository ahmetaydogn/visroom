"""Taramada mobilyaya ikinci bakış. Model yerine iki çözünürlükte sentetik tespitler kullan."""

import runpy
import sys
from datetime import datetime
from unittest.mock import Mock, call

import numpy as np
import pytest
from PIL import Image

from app import gpulock, kesfet
from app.config import Settings
from app.models import Anchor, Item, Observation, Room
from app.spatial import Box, is_headboard
from app.worker import pipeline, vision
from app.worker.vision import Detection, merge_furniture

DESK = Box(0, 50, 100, 100)
HALF = Box(0, 50, 50, 100)  # IoU tam 0,50
FAR = Box(110, 50, 190, 100)


@pytest.mark.parametrize("confidence", [.3, .5, .9])
def test_merge_synonyms_at_iou_threshold_and_keep_other_objects(confidence):
    desk = Detection("desk", DESK, .5)
    table = Detection("table", HALF, confidence)
    other = Detection("desk", FAR, .4)
    primary, small = [desk], [table, other]
    winner, extra = merge_furniture(primary, small, [{"desk", "table"}])
    assert winner is (table if confidence > desk.conf else desk)
    assert extra is other
    assert primary == [desk] and small == [table, other]


def test_merge_keeps_distinct_anchors_and_items_even_in_the_same_box():
    desk = Detection("desk", DESK, .31)
    cup = Detection("cup", DESK, .4)
    chair = Detection("chair", DESK, .8)
    table = Detection("table", DESK, .72)
    groups = [{"desk", "table"}, {"chair"}]
    assert merge_furniture([desk, cup], [chair, table, Detection("cup", DESK, .99)], groups) == [cup, chair, table]
    assert merge_furniture([desk], [table], [{"desk"}, {"table"}]) == [desk, table]
    # "table" iki grubun da adayı. İlk grupta elenmesi ikinci gruba kaybettirmesin.
    groups = [{"desk", "table"}, {"coffee table", "table"}]
    stronger = Detection("desk", DESK, .9)
    assert merge_furniture([table], [stronger], groups) == [table, stronger]


def test_second_look_restores_box_and_boolean_mask_and_rejects_decoys():
    image = Image.new("RGB", (2560, 1440))
    mask = np.zeros((720, 1280), dtype=bool)
    mask[50:100, :100] = True
    v = Mock()
    v.detect.return_value = [
        Detection("table", Box(0, 50, 100, 100, mask=mask), .83),
        *(Detection(p, DESK, .99) for p in ("carpet", "rug", "cup")),
    ]
    weak = Detection("desk", Box(0, 100, 200, 200), .31)
    found, = vision.second_look(v, image, [weak], [{"desk", "table"}])
    v.detect.assert_called_once()
    small, prompts = v.detect.call_args.args
    assert small.size == (1280, 720) and v.detect.call_args.kwargs == {"imgsz": 640}
    assert prompts == ["carpet", "desk", "rug", "table"]
    assert found == Detection("table", weak.box, .83)
    assert found.box.mask.dtype == np.bool_ and found.box.mask.shape == (1440, 2560)
    assert found.box.mask[100:200, :200].all() and found.box.mask.sum() == 4 * mask.sum()


@pytest.mark.parametrize("small, expected", [
    ([], []),
    ([Detection("rug", DESK, .95)], []),
    ([Detection("bed", HALF, .3)], [DESK]),
    ([Detection("bed", FAR, .4)], [FAR]),
    ([Detection("bed", HALF, .9)], [HALF]),
])
def test_bed_requires_confirmation_at_its_own_location(small, expected):
    v = Mock()
    v.detect.return_value = small
    primary = [Detection("bed", DESK, .8)]
    result = vision.second_look(v, Image.new("RGB", (200, 100)), primary, [{"bed"}])
    assert [d.box for d in result] == expected


def _catalog(session, anchors, item, support=()):
    room = Room(name="oda", anchors=anchors)
    session.add_all([room, Item(name="eşya", detector_prompt=item)])
    session.flush()
    settings = Settings(support_prompts=list(support), distractor_prompts=[])
    obs = Observation(room_id=room.id, source="photo")
    return pipeline._prepare_catalog(session, obs, settings, datetime(2026, 12, 1))


@pytest.mark.parametrize("prompt, levels", [(None, None), ("shelf", 4), ("desk", None)])
def test_no_extra_pass_without_an_eligible_anchor(db_session, prompt, levels):
    anchors = [Anchor(name="çapa", detector_prompt=prompt, shelf_levels=levels)] if prompt else []
    catalog = _catalog(db_session, anchors, "desk, cup")
    frame = pipeline._Frame.prepare(Image.new("RGB", (200, 100)), 200)
    v = Mock()
    v.detect.return_value = [Detection("desk", DESK, .5)]
    pipeline._detect_frame(v, frame, catalog)
    v.detect.assert_called_once_with(frame.work_img, catalog.main_prompts)
    assert frame.dets == [Detection("desk", DESK, .5)]


def test_one_furniture_pass_between_support_and_shelf_then_tv(db_session):
    catalog = _catalog(db_session, [
        Anchor(name="masa", detector_prompt="desk, table"),
        Anchor(name="kanepe", detector_prompt="sofa, bed"),
        Anchor(name="raf", detector_prompt="bookshelf, shelf", shelf_levels=3),
        Anchor(name="ünite", detector_prompt="tv stand, tv cabinet"),
    ], " TABLE, bed", support=["keyboard"])
    frame = pipeline._Frame.prepare(Image.new("RGB", (200, 100)), 200)
    shared = [Detection("table", DESK, .35), Detection("bed", FAR, .4)]
    keyboard = Detection("keyboard", HALF, .8)
    shelf = Detection("bookshelf", Box(0, 0, 200, 95), .8)
    v = Mock()
    v.detect.side_effect = [
        [*shared, Detection("shelf", Box(0, 0, 200, 50), .9)], [keyboard],
        [Detection("desk", DESK, .93), Detection("table", DESK, .99)], [shelf], [],
    ]
    pipeline._detect_frame(v, frame, catalog)
    assert v.detect.call_args_list[:4] == [
        call(frame.work_img, catalog.main_prompts),
        call(frame.work_img, ["keyboard"]),
        call(frame.work_img, ["carpet", "desk", "rug", "sofa", "tv cabinet", "tv stand"], imgsz=640),
        call(frame.work_img, ["bookshelf", "shelf"], imgsz=640),
    ]
    assert v.detect.call_count == 5
    assert "tv" in v.detect.call_args.args[1] and v.detect.call_args.kwargs == {"imgsz": 640}
    assert frame.dets == [*shared, keyboard, Detection("desk", DESK, .93), shelf]


@pytest.mark.parametrize("mode", ["degerlendir", "tek-bakis", "kesfet", "oda"])
def test_measurement_tools_use_worker_second_look(tmp_path, monkeypatch, capsys, mode):
    Image.new("RGB", (200, 100)).save(tmp_path / "oda.png")
    v = Mock()
    v.detect.side_effect = [[Detection("desk", DESK, .31)], [], [Detection("desk", DESK, .85)]]
    v.depth_map.return_value = None
    spy = Mock(wraps=pipeline.second_look)
    monkeypatch.setattr(vision, "second_look", spy)
    monkeypatch.setattr(vision, "Vision", lambda: v)
    monkeypatch.setattr(gpulock, "unload_ollama_if_loaded", Mock())
    if mode in {"degerlendir", "tek-bakis"}:
        (tmp_path / "beklenen.json").write_text('{"oda.png": {}}', encoding="utf-8")
        args = ["--tek-bakis"] if mode == "tek-bakis" else []
        monkeypatch.setattr(sys, "argv", ["degerlendir", *args, str(tmp_path)])
        monkeypatch.delitem(sys.modules, "app.degerlendir", raising=False)
        runpy.run_module("app.degerlendir", run_name="__main__")
        output = capsys.readouterr().out
        if args:
            spy.assert_not_called()
            assert [c.kwargs for c in v.detect.call_args_list] == [{}, {}]
            assert "çapa: desk 0.31" in output
            return
        assert "çapa: desk 0.85" in output
    else:
        record, = kesfet.scan_folder(tmp_path, room_mode=mode == "oda", limit=0)["kayitlar"]
        anchor = record["capalar"]["desk"] if mode == "oda" else record["capa"]
        assert anchor["guven"] == .85
    spy.assert_called_once()
    assert spy.call_args.args[0] is v
    assert [c.kwargs for c in v.detect.call_args_list] == [{}, {}, {"imgsz": 640}]


HEADBOARD, HEADBOARD_BED = Box(700, 80, 1000, 460), Box(730, 450, 1000, 1000)  # gerçek kare: deri başlık


@pytest.mark.parametrize("chair,bed,expected", [
    (HEADBOARD, HEADBOARD_BED, True),
    (Box(100, 0, 500, 300), Box(0, 250, 1000, 900), False),      # yatağın arkasındaki sandalye, genişlik 0,40
    (Box(0, 0, 900, 200), Box(0, 500, 1000, 900), False),        # yatağa değmiyor
    (Box(0, 300, 900, 800), Box(0, 400, 1000, 900), False),      # yatağın önünde
    (Box(600, 0, 1500, 300), Box(0, 250, 1000, 900), False),     # yana taşıyor
    (Box(0, 0, 0, 0), HEADBOARD_BED, False),
])
def test_headboard_is_as_wide_as_the_bed_and_ends_at_its_top(chair, bed, expected):
    assert is_headboard(chair, bed) is expected


@pytest.mark.parametrize("bed_conf,left", [(.45, ["bed"]), (.34, ["bed", "chair"])])
def test_scan_and_setup_drop_the_headboard_but_keep_the_real_chair(bed_conf, left):
    bed = Detection("bed", HEADBOARD_BED, bed_conf)
    headboard = Detection("chair", HEADBOARD, .78)
    assert sorted(d.prompt for d in merge_furniture([bed], [bed, headboard], [{"bed"}, {"chair"}])) == left
    real = Detection("chair", Box(100, 600, 400, 950), .39)
    assert real in merge_furniture([bed], [bed, headboard, real], [{"bed"}, {"chair"}])

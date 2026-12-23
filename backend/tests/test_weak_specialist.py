"""H2+ takviyesi ve 8 GB VRAM için aşama sırası. GPU ve gerçek ağırlık gerekmez."""

import json
import sys
import weakref
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from app import degerlendir
from app.config import Settings
from app.models import Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting
from app.spatial import Box
from app.worker import pipeline, vision
from app.worker.vision import Detection, Vision, needed_specialist_prompts


def _det(prompt):
    return Detection(prompt, Box(10, 30, 30, 55), 0.8)


@pytest.mark.parametrize("prompt", ["notebook", "open notebook", "spiral notebook"])
def test_notebook_uses_first_requested_name_unless_any_variant_found(prompt):
    requested = ["book", prompt, "open notebook", "notebook"]
    assert needed_specialist_prompts(requested, [_det("book")]) == (prompt, [])
    assert needed_specialist_prompts(["spiral notebook"], [_det(prompt)]) == (None, [])


def test_missing_groups_keep_order_and_skip_all_variants_of_detected_group():
    prompts = ["boom mic", "microphone", "boom mic", "airpods case", "earbuds case", "airpods case"]
    assert needed_specialist_prompts(prompts, []) == (
        None, ["boom mic", "microphone", "airpods case", "earbuds case"],
    )
    assert needed_specialist_prompts(prompts, [_det("desk microphone")]) == (None, ["airpods case", "earbuds case"])
    assert needed_specialist_prompts(prompts, [_det("earphone case")]) == (None, ["boom mic", "microphone"])
    found = [_det("studio microphone"), _det("charging case")]
    assert needed_specialist_prompts(["open notebook", *prompts], found) == ("open notebook", [])


def test_earbuds_neither_request_nor_satisfy_case():
    assert needed_specialist_prompts(["earbuds", "earphone", "case"], []) == (None, [])
    assert needed_specialist_prompts(["earbuds case"], [_det("earbuds")]) == (None, ["earbuds case"])
    assert needed_specialist_prompts(["earbuds", "condenser microphone"], [_det("earbuds case")]) == (
        None, ["condenser microphone"],
    )


def test_settings_defaults():
    s = Settings()
    assert s.notebook_specialist_weights == s.weak_openvocab_weights == ""
    assert not s.specialists_enabled
    assert (s.notebook_specialist_conf, s.weak_openvocab_conf) == (0.25, 0.50)
    assert s.weak_openvocab_context_prompts == ["desk", "laptop", "bottle", "cup", "computer mouse", "pen", "book"]


@pytest.mark.parametrize("field", ["notebook_specialist_conf", "weak_openvocab_conf"])
def test_confidence_bounds(field):
    for value in (0, 1.2):
        with pytest.raises(ValidationError) as exc:
            Settings(**{field: value})
        assert exc.value.errors()[0]["loc"] == (field,)
    assert getattr(Settings(**{field: 1.0}), field) == 1.0


@pytest.fixture
def fake_yolo(monkeypatch, tmp_path):
    mod = SimpleNamespace(YOLOE=Mock(), settings=Mock(), free=Mock())
    monkeypatch.setitem(sys.modules, "ultralytics", mod)
    monkeypatch.setattr(vision, "_free_cuda", mod.free)
    mod.weights = str(tmp_path / "model.pt")
    (tmp_path / "model.pt").touch()
    return mod


def _result(*names, masks=None):
    boxes = MagicMock()
    boxes.__len__.return_value = len(names)
    boxes.xyxy.tolist.return_value = [[i, 0, i + 1, 2] for i in range(len(names))]
    boxes.cls.int.return_value.tolist.return_value = list(range(len(names)))
    boxes.conf.tolist.return_value = [0.85] * len(names)
    result = SimpleNamespace(names=dict(enumerate(names)), boxes=boxes, masks=None)
    if masks is not None:
        result.masks = Mock()
        result.masks.data.cpu.return_value.numpy.return_value = masks
    return [result]


def test_disabled_returns_before_planning(fake_yolo, monkeypatch):
    monkeypatch.setattr(vision, "needed_specialist_prompts", Mock(side_effect=AssertionError))
    dets = [_det("desk")]
    Vision().supplement_weak_frames([(Image.new("RGB", (8, 8)), ["notebook", "microphone"], dets)])
    assert dets == [_det("desk")]
    fake_yolo.YOLOE.assert_not_called()
    fake_yolo.free.assert_not_called()


def test_no_missing_group_skips_both_models(fake_yolo):
    v = Vision()
    v.s.notebook_specialist_weights = v.s.weak_openvocab_weights = fake_yolo.weights
    v.supplement_weak_frames([
        (Image.new("RGB", (8, 8)), ["notebook", "boom mic", "earbuds"], [_det("open notebook"), _det("microphone")]),
    ])
    fake_yolo.YOLOE.assert_not_called()
    fake_yolo.free.assert_not_called()


def test_missing_weights_warn_once_per_model_without_loading(fake_yolo, tmp_path, caplog):
    v = Vision()
    v.s.notebook_specialist_weights = str(tmp_path / "defter.pt")
    v.s.weak_openvocab_weights = str(tmp_path / "diger.pt")
    frames = [(Image.new("RGB", (8, 8)), ["notebook", "microphone"], []) for _ in range(3)]
    v.supplement_weak_frames(frames)
    assert caplog.text.count("defter.pt") == caplog.text.count("diger.pt") == 1
    assert all(not dets for _, _, dets in frames)
    fake_yolo.YOLOE.assert_not_called()
    fake_yolo.free.assert_not_called()


def test_missing_notebook_weights_do_not_block_openvocab(fake_yolo, tmp_path):
    v = Vision()
    v.s.notebook_specialist_weights = str(tmp_path / "eksik.pt")
    v.s.weak_openvocab_weights = fake_yolo.weights
    model = fake_yolo.YOLOE.return_value
    model.predict.return_value = _result("notebook", "microphone", "earbuds case")
    dets = []
    v.supplement_weak_frames([(Image.new("RGB", (8, 8)), ["notebook", "microphone", "earbuds"], dets)])
    fake_yolo.YOLOE.assert_called_once_with(fake_yolo.weights)
    assert [d.prompt for d in dets] == ["microphone"]
    fake_yolo.free.assert_called_once_with()


def test_notebook_filters_and_renames_with_mask(fake_yolo):
    v = Vision()
    v.s.notebook_specialist_weights = fake_yolo.weights
    v.s.notebook_specialist_conf = 0.4
    image = Image.new("RGB", (3, 2))
    masks = np.zeros((3, 2, 3))
    masks[1, 0] = [0.5, 0.6, 0.3]
    model = fake_yolo.YOLOE.return_value
    model.predict.return_value = _result("book", "notebook", "open notebook", masks=masks)
    dets = [_det("desk")]
    v.supplement_weak_frames([
        (image, ["open notebook", "notebook"], dets),
        (image, ["spiral notebook"], [_det("notebook")]),
    ], imgsz=640)
    fake_yolo.settings.update.assert_called_once_with({"sync": False})
    fake_yolo.YOLOE.assert_called_once_with(fake_yolo.weights)
    model.predict.assert_called_once_with(image, conf=0.4, imgsz=640, retina_masks=True, verbose=False)
    model.set_classes.assert_not_called()
    assert dets == [_det("desk"), Detection("open notebook", Box(1, 0, 2, 2), 0.85)]
    np.testing.assert_array_equal(dets[1].box.mask, masks[1] > 0.5)
    fake_yolo.free.assert_called_once_with()


def test_openvocab_cache_and_filter_per_frame(fake_yolo):
    v = Vision()
    v.s.weak_openvocab_weights = fake_yolo.weights
    v.s.weak_openvocab_context_prompts = ["desk", "cup", "desk"]
    v.s.weak_openvocab_conf = 0.65
    model = fake_yolo.YOLOE.return_value
    model.get_text_pe.side_effect = ["a", "b"]
    model.predict.return_value = _result("desk", "microphone", "earbuds case", "cup", "earbuds")
    image = Image.new("RGB", (8, 8))
    prompts = ["earbuds case", "microphone"]
    frames = [(image, prompts, [_det(p)]) for p in ["airpods case", "boom mic", "charging case"]]
    v.supplement_weak_frames(frames)
    mic = ["cup", "desk", "microphone"]
    case = ["cup", "desk", "earbuds case"]
    fake_yolo.YOLOE.assert_called_once_with(fake_yolo.weights)
    assert model.get_text_pe.call_args_list == [call(mic), call(case)]
    assert model.set_classes.call_args_list == [call(mic, "a"), call(case, "b"), call(mic, "a")]
    assert model.predict.call_args_list == [
        call(image, conf=0.65, imgsz=v.s.detect_imgsz, retina_masks=True, verbose=False)
    ] * 3
    assert [[d.prompt for d in dets] for _, _, dets in frames] == [
        ["airpods case", "microphone"], ["boom mic", "earbuds case"], ["charging case", "microphone"],
    ]
    assert all(dets[-1].box.mask is None for _, _, dets in frames)
    assert not v._text_pe_cache
    fake_yolo.free.assert_called_once_with()


@pytest.mark.parametrize("prompt", ["notebook", "microphone"])
@pytest.mark.parametrize("stage", ["load", "predict"])
def test_specialist_cleanup_on_error(fake_yolo, prompt, stage):
    v = Vision()
    v.s.notebook_specialist_weights = v.s.weak_openvocab_weights = fake_yolo.weights
    failing = fake_yolo.YOLOE if stage == "load" else fake_yolo.YOLOE.return_value.predict
    failing.side_effect = RuntimeError("deneme")
    with pytest.raises(RuntimeError, match="deneme"):
        v.supplement_weak_frames([(Image.new("RGB", (8, 8)), [prompt], [])])
    fake_yolo.free.assert_called_once_with()
    assert v._detector is None and not v._text_pe_cache


def test_models_and_text_embeddings_released_between_stages(fake_yolo, tmp_path):
    v = Vision()
    (tmp_path / "defter.pt").touch()
    v.s.notebook_specialist_weights = str(tmp_path / "defter.pt")
    v.s.weak_openvocab_weights = fake_yolo.weights
    events = []
    live = weakref.WeakSet()

    class Embedding:
        pass

    class Detector:
        def __init__(self, weights):
            assert not live
            events.append(weights)
            live.add(self)

        def get_text_pe(self, classes):
            pe = Embedding()
            live.add(pe)
            return pe

        def set_classes(self, classes, pe):
            self.pe = pe

        def predict(self, image, **kwargs):
            return _result()

    def free():
        assert not live
        events.append("boşalt")

    fake_yolo.YOLOE = Detector
    fake_yolo.free.side_effect = free
    v._detector = Detector("taban")
    v.supplement_weak_frames([(Image.new("RGB", (8, 8)), ["notebook", "microphone"], []) for _ in range(2)])
    assert events == [
        "taban", "boşalt", v.s.notebook_specialist_weights, "boşalt", v.s.weak_openvocab_weights, "boşalt",
    ]


@pytest.mark.parametrize("source", [ObservationSource.photo, ObservationSource.video])
def test_pipeline_batches_specialists_before_depth_and_matching(db_session, monkeypatch, source):
    video = source == ObservationSource.video
    n = 3 if video else 1
    images = [Image.new("RGB", (200, 200), (i, 0, 0)) for i in range(n)]
    s = Settings(max_image_side=100, weak_openvocab_weights="model.pt", vlm_enabled=False,
                 support_prompts=["keyboard"], distractor_prompts=[])
    room = Room(name="oda")
    desk = Anchor(room=room, name="masa", detector_prompt="desk")
    vector = [1.0] + [0.0] * (s.embed_dim - 1)
    ref = ItemReference(image_path="ref.jpg", embedding=vector)
    item = Item(name="mikrofon", detector_prompt="microphone", references=[ref])
    db_session.add_all([desk, item])
    db_session.flush()
    obs = Observation(room_id=room.id, source=source, image_path="oda.mp4" if video else "oda.png")
    db_session.add(obs)
    db_session.commit()

    def detect(image, prompts, *, imgsz=None):
        if imgsz is not None:
            assert imgsz == 640 and prompts == ["carpet", "desk", "rug"]
            return [Detection("desk", Box(0, 50, 100, 100), 0.95)]
        if prompts == ["keyboard"]:
            return []
        return [Detection("desk", Box(0, 50, 100, 100), 0.9)]

    def supplement(frames):
        assert len(frames) == n
        for i, (image, prompts, dets) in enumerate(frames):
            assert image is v.detect.call_args_list[3 * i].args[0]
            assert image.size == (100, 100) and prompts == ["desk", "microphone"]
            assert [d.prompt for d in dets] == ["desk"]
            assert dets[0].conf == 0.95
            dets.append(_det("microphone"))

    v = Mock(spec=Vision)
    v.detect.side_effect = detect
    v.supplement_weak_frames.side_effect = supplement
    v.depth_map.return_value = None
    v.embed.return_value = [vector]
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "get_settings", lambda: s)
    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    monkeypatch.setattr(pipeline, "gpu_lock", Mock(return_value=nullcontext()))
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", Mock())
    monkeypatch.setattr(pipeline, "open_image", Mock(return_value=images[0]))
    monkeypatch.setattr(pipeline, "extract_keyframes", Mock(return_value=images))
    pipeline.process_observation(obs.id)
    assert [c[0] for c in v.method_calls] == (
        ["detect"] * (3 * n) + ["unload_detector", "supplement_weak_frames"]
        + ["depth_map"] * n + ["unload_depth"] + ["embed"] * n + ["unload"]
    )
    row = db_session.query(Sighting).one()
    assert (row.item_id, row.anchor_id, row.relation) == (item.id, desk.id, Relation.on)
    assert row.bbox == [20, 60, 60, 110]
    if video:
        assert row.detail["video_frames"] == n


@pytest.mark.parametrize("enabled, use_specialist", [(True, True), (True, False), (False, True)])
def test_evaluate_batches_and_skips_empty_images(tmp_path, monkeypatch, enabled, use_specialist):
    labels = {"a.png": {}, "b.png": {"notebook": "not_on"}, "c.png": {}}
    (tmp_path / "beklenen.json").write_text(json.dumps(labels), encoding="utf-8")
    images = [Image.new("RGB", (100, 100), (i, 0, 0)) for i in range(3)]
    s = Settings(notebook_specialist_weights="defter.pt" if enabled else "")
    v = Mock(spec=Vision)
    v.detect.side_effect = [[_det("desk")]] + [[] for _ in range(8)]
    v.depth_map.return_value = None
    draw = Mock()

    def supplement(frames):
        assert [image for image, _, _ in frames] == images
        assert all("notebook" in prompts and "keyboard" not in prompts for _, prompts, _ in frames)
        frames[1][2].append(_det("notebook"))

    v.supplement_weak_frames.side_effect = supplement
    monkeypatch.setattr(degerlendir, "get_settings", lambda: s)
    monkeypatch.setattr(degerlendir, "Vision", lambda: v)
    monkeypatch.setattr(degerlendir, "open_image", Mock(side_effect=images))
    monkeypatch.setattr(degerlendir, "_draw", draw)
    v.attach_mock(draw, "draw")
    if use_specialist:
        degerlendir.evaluate(tmp_path)
    else:
        degerlendir.evaluate(tmp_path, use_specialist=False)
    active = enabled and use_specialist
    assert [c[0] for c in v.method_calls] == (
        ["detect"] * 9 + ["unload_detector"] + (["supplement_weak_frames"] if active else [])
        + ["depth_map"] * (2 if active else 1) + ["unload_depth"] + ["draw"] * 3
    )
    assert v.detect.call_args_list[2::3] == [
        call(image, ["carpet", "desk", "rug", "table"], imgsz=640) for image in images
    ]
    assert v.depth_map.call_args_list == [call(images[0])] + ([call(images[1])] if active else [])
    assert draw.call_args_list[1].args[2] == ([_det("notebook")] if active else [])

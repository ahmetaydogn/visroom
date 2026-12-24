"""Yerel eşleştirme, bulut araması ve konum doğrulamasının ortak akışı."""

import logging
from collections import defaultdict
from pathlib import Path
from threading import Barrier, Event, Lock, get_ident
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from PIL import Image

from app.config import get_settings
from app.models import (
    EMBED_DIM, Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting,
)
from app.spatial import Box
from app.worker import pipeline, vlm
from app.worker.vision import Detection

DESK = Detection("desk", Box(0, 100, 150, 180), 0.95)
PHONE = Detection("phone", Box(20, 70, 50, 110), 0.8)
ON_DESK = Box(40, 140, 100, 220)  # özgün fotoğraf 400x400, çalışma boyutu 200x200
UNCERTAIN = Box(120, 220, 180, 340)
EMBEDDING = [1.0] + [0.0] * (EMBED_DIM - 1)


@pytest.fixture
def scene(monkeypatch, db_session):
    s = get_settings()
    s.vlm_provider, s.vlm_reference_search_enabled = "openai_compat", True
    s.max_image_side, s.support_prompts = 200, []
    media = Path(s.media_dir)
    media.mkdir()
    photo = media / "foto.png"
    Image.new("RGB", (400, 400), "white").save(photo)
    room = Room(name="Oda")
    desk = Anchor(room=room, name="Masa", detector_prompt="desk")
    db_session.add(desk)
    db_session.flush()
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path=str(photo))
    db_session.add(obs)

    def item(name, prompt, count=1):
        it = Item(name=name, detector_prompt=prompt)
        for n in range(count):
            path = media / f"{name}-{n}.png"
            Image.new("RGB", (100, 80), (n, 0, 0)).save(path)
            it.references.append(ItemReference(image_path=str(path), bbox=[10, 5, 40, 65], embedding=EMBEDDING))
        db_session.add(it)
        db_session.flush()
        return it

    target = item("Benim termosum", "Thermos, bottle")
    v = Mock()
    v.depth_map.return_value = np.ones((200, 200), dtype=float)
    v.embed.return_value = [EMBEDDING]
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", Mock())
    monkeypatch.setattr(pipeline, "save_evidence_image", Mock(wraps=pipeline.save_evidence_image))
    monkeypatch.setattr(pipeline, "ask_on", Mock(return_value=True))
    monkeypatch.setattr(pipeline, "sharpness_score", lambda image: image.getpixel((0, 0))[0])
    monkeypatch.setattr(pipeline, "find_reference", Mock(return_value=ON_DESK))

    def run(*detections, video=None):
        db_session.commit()
        if video is None:
            v.detect.side_effect = [list(detections), []]
            pipeline._process_photo(db_session, obs)
        else:
            obs.source = ObservationSource.video
            images = [Image.new("RGB", (400, 400), (score, 0, 0)) for score, _ in video]
            v.detect.side_effect = [batch for _, main in video for batch in (main, [])]
            pipeline._process_video(db_session, obs, images=images, seen_at=obs.created_at)
        db_session.commit()
        return db_session.query(Sighting).order_by(Sighting.item_id).all()

    return SimpleNamespace(run=run, target=target, item=item, s=s, v=v, desk=desk, obs=obs)


def test_photo_after_dino_rejection_before_location_and_original_evidence(scene, monkeypatch):
    scene.v.embed.return_value = [[0.0, 1.0] + [0.0] * (EMBED_DIM - 2)]
    events = []

    def find(image, name, refs):
        scene.v.unload.assert_called_once()
        assert vlm._budget.get() is not None
        assert image.size == (400, 400) and name == "thermos" and [r.size for r in refs] == [(30, 60)]
        events.append("ara")
        return UNCERTAIN

    def verify(image, box, item, anchor):
        assert image.size == (200, 200) and (item, anchor) == ("thermos", "desk")
        assert (box.x1, box.y1, box.x2, box.y2, box.depth) == (60, 110, 90, 170, 1.0)
        events.append("doğrula")
        return True

    monkeypatch.setattr(pipeline, "find_reference", find)
    monkeypatch.setattr(pipeline, "ask_on", verify)
    sg, = scene.run(DESK, Detection("bottle", Box(60, 110, 90, 170), 0.9))
    assert events == ["ara", "doğrula"]
    assert (sg.item_id, sg.anchor_id, sg.relation) == (scene.target.id, scene.desk.id, Relation.on)
    assert sg.confidence == 0.70 and sg.detail == {"source": "vlm_reference"}
    assert sg.bbox == [120, 220, 180, 340]
    assert Path(sg.evidence_path).is_file()
    call = pipeline.save_evidence_image.call_args
    assert call.args[0].size == (400, 400) and call.args[1] == sg.bbox
    assert call.kwargs["anchor_bbox"] == [0, 200, 300, 360]


def test_only_reference_feature_uses_geometry_and_samples_ordered_crops(scene):
    scene.s.vlm_enabled = False
    scene.target.detector_prompt = "book"
    other = scene.item("Kulaklığım", "Headphones, headset", 7)
    other.references.reverse()
    sg, = scene.run(DESK)
    scene.v.unload.assert_called_once()
    pipeline.find_reference.assert_called_once()
    _, name, refs = pipeline.find_reference.call_args.args
    assert name == "headphones"
    assert [ref.getpixel((0, 0))[0] for ref in refs] == [0, 2, 4, 6]
    assert (sg.item_id, sg.relation, sg.bbox) == (other.id, Relation.on, [40, 140, 100, 220])
    assert sg.detail == {"source": "vlm_reference"} and sg.confidence == 0.70
    pipeline.ask_on.assert_not_called()


@pytest.mark.parametrize("answer", [False, None])
def test_no_location_no_record(scene, answer):
    pipeline.find_reference.return_value = UNCERTAIN
    pipeline.ask_on.return_value = answer
    assert scene.run(DESK) == []
    pipeline.ask_on.assert_called_once()
    pipeline.save_evidence_image.assert_not_called()


@pytest.mark.parametrize("reason", ["yerel", "kapalı", "bütçe", "kitap", "çapasız", "gömme", "kutu", "dosya", "yol"])
def test_no_reference_calls(scene, reason, caplog, tmp_path):
    caplog.set_level(logging.INFO)
    ref = scene.target.references[0]
    scene.s.vlm_enabled = False
    if reason == "yerel":
        scene.s.vlm_provider = "ollama"
    elif reason == "kapalı":
        scene.s.vlm_reference_search_enabled = False
    elif reason == "bütçe":
        scene.s.vlm_budget_seconds = 0
    elif reason == "kitap":
        scene.target.detector_prompt = "book"
    elif reason == "gömme":
        ref.embedding = None
    elif reason == "kutu":
        ref.bbox = None
    elif reason == "dosya":
        ref.image_path = str(Path(scene.s.media_dir) / "eksik.jpg")
    elif reason == "yol":
        ref.image_path = str(tmp_path / "dışarıda.png")
        Image.new("RGB", (80, 80)).save(ref.image_path)
    assert (scene.run() if reason == "çapasız" else scene.run(DESK)) == []
    pipeline.find_reference.assert_not_called()
    if reason == "kutu":
        assert f"Referans {ref.id} için kutu yok" in caplog.text


@pytest.mark.parametrize("video", [False, True])
def test_detection_without_location_is_seen_even_in_another_frame(scene, video):
    local = Detection("thermos", Box(170, 0, 190, 40), 0.9)
    rows = scene.run(video=[(1, [local]), (9, [DESK])]) if video else scene.run(DESK, local)
    assert rows == []
    pipeline.find_reference.assert_not_called()


@pytest.mark.parametrize("collision", ["eşya", "çapa", "diğer referans"])
def test_same_object_rejected_at_half_iou(scene, collision):
    if collision == "çapa":
        pipeline.find_reference.return_value = Box(0, 200, 150, 360)
        assert scene.run(DESK) == []
    elif collision == "eşya":
        phone = scene.item("Telefon", "phone", 0)
        pipeline.find_reference.return_value = Box(40, 140, 70, 220)
        sg, = scene.run(DESK, PHONE)
        assert sg.item_id == phone.id
    else:
        scene.item("Şişe", "bottle")
        sg, = scene.run(DESK)
        assert sg.item_id == scene.target.id
        assert pipeline.find_reference.call_count == 2
    pipeline.find_reference.assert_called()


def test_network_failure_preserves_other_items(scene, monkeypatch):
    phone = scene.item("Telefon", "phone", 0)
    monkeypatch.setattr(pipeline, "find_reference", vlm.find_reference)
    post = Mock(side_effect=httpx.ReadTimeout("zaman aşımı"))
    monkeypatch.setattr(httpx, "post", post)
    sg, = scene.run(DESK, PHONE)
    post.assert_called_once()
    assert sg.item_id == phone.id and sg.relation == Relation.on


def test_video_local_fare_and_cloud_farem_share_one_record_and_evidence(scene, caplog):
    caplog.set_level(logging.INFO)
    scene.target.name, scene.target.detector_prompt = "Fare", "Mouse, computer mouse"
    other = scene.item("Farem", "mouse", 3)
    local = Detection("computer mouse", PHONE.box, .9)
    sg, = scene.run(video=[(10, [DESK, local]), (30, [DESK])])
    assert (sg.item_id, sg.detail["video_frames"], sg.confidence) == (scene.target.id, 1, 1)
    pipeline.find_reference.assert_called_once()
    image, prompt, refs = pipeline.find_reference.call_args.args
    assert (image.getpixel((0, 0))[0], prompt, len(refs)) == (30, "mouse", 3)
    pipeline.save_evidence_image.assert_called_once()
    assert pipeline.save_evidence_image.call_args.args[0].getpixel((0, 0))[0] == 10
    assert caplog.text.count(f"eşya {other.id} ikiz sayıldı") == 1


def test_video_best_anchored_frames_until_first_acceptance(scene):
    def find(image, name, refs):
        scene.v.unload.assert_called_once()
        assert vlm._budget.get() is not None
        return None if image.getpixel((0, 0))[0] == 70 else UNCERTAIN

    pipeline.find_reference.side_effect = find
    sg, = scene.run(video=[(50, [DESK]), (70, [DESK]), (90, []), (60, [DESK])])
    assert [c.args[0].getpixel((0, 0))[0] for c in pipeline.find_reference.call_args_list] == [70, 60]
    pipeline.ask_on.assert_called_once()
    assert sg.relation == Relation.on and sg.confidence == 0.70
    assert sg.detail == {"source": "vlm_reference", "video_frames": 1, "video_total_frames": 4}
    evidence, bbox = pipeline.save_evidence_image.call_args.args
    assert evidence.getpixel((0, 0))[0] == 60 and bbox == [120, 220, 180, 340]


def test_video_search_error_skips_item_but_keeps_scanning(scene):
    other = scene.item("Kupa", "mug")
    pipeline.find_reference.side_effect = [vlm.ReferenceSearchError("bozuk yanıt"), ON_DESK]
    sg, = scene.run(video=[(1, [DESK]), (2, [DESK])])
    assert [c.args[1] for c in pipeline.find_reference.call_args_list] == ["thermos", "mug"]
    assert sg.item_id == other.id and sg.detail["video_frames"] == 1


def test_reference_search_shares_budget_with_location_and_missing_items(scene, monkeypatch):
    scene.s.vlm_missing_items_enabled = True
    scene.s.vlm_budget_seconds = 10
    scene.item("Telefon", "phone", 0)
    monkeypatch.setattr(pipeline, "find_reference", vlm.find_reference)
    monkeypatch.setattr(pipeline, "ask_on", vlm.ask_on)
    monkeypatch.setattr(pipeline, "find_missing_items", Mock(return_value={}))
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(vlm, "time", SimpleNamespace(monotonic=lambda: clock.now))
    answers = iter(['{"found":true,"confidence":95,"box":[300,550,450,850]}', '{"same":true}', "yes"])

    def respond(*args, **kwargs):
        clock.now += 3
        return next(answers)

    chat = Mock(side_effect=respond)
    monkeypatch.setattr(vlm.cloud_ai, "chat_completion", chat)
    sg, = scene.run(DESK)
    assert [c.kwargs["timeout"] for c in chat.call_args_list] == [10, 7, 4]
    assert sg.detail["source"] == "vlm_reference" and sg.confidence == 0.70
    assert sg.bbox == [120, 220, 180, 340]
    pipeline.find_missing_items.assert_called_once()
    assert pipeline.find_missing_items.call_args.args[1] == ["phone"]


@pytest.mark.parametrize("limit", [0, 1, 2])
def test_video_frame_limit_per_item_and_overlap_continues(scene, limit):
    scene.s.vlm_enabled = False
    scene.s.video_max_missing_vlm_frames = limit
    other = scene.item("Kupa", "mug")
    scene.item("Telefon", "phone", 0)
    pipeline.find_reference.side_effect = lambda image, name, refs: ON_DESK if name == "mug" else None
    rows = scene.run(video=[(30, [DESK, PHONE]), (10, [DESK]), (20, [DESK])])
    assert [(c.args[1], c.args[0].getpixel((0, 0))[0]) for c in pipeline.find_reference.call_args_list] == [
        (name, score) for name in ("thermos", "mug") for score in [30, 20][:limit]
    ]
    assert any(sg.item_id == other.id for sg in rows) == (limit == 2)
    pipeline.ask_on.assert_not_called()


@pytest.mark.parametrize("first", ["thermos", "mug"])
def test_parallel_overlap_is_resolved_in_id_order_on_main_thread(scene, monkeypatch, first):
    other = scene.item("Kupa", "mug")
    main = get_ident()
    crops, locate = pipeline._reference_crops, pipeline._locate
    prepared, located, calls = [], [], defaultdict(list)
    both, answered = Barrier(2, timeout=5), Event()

    def prepare(item, directory):
        assert get_ident() == main
        prepared.append(item.id)
        return crops(item, directory)

    def find(image, name, refs):
        assert get_ident() != main
        assert [ref.size for ref in refs] == [(30, 60)]
        score = image.getpixel((0, 0))[0]
        calls[name].append(score)
        if score == 90:
            both.wait()
            if name == first:
                answered.set()
            else:
                assert answered.wait(5)
            return ON_DESK
        if score == 70:
            return Box(0, 200, 150, 360)  # Çapanın yarısı, bu kare de elenmeli.
        return ON_DESK

    def locate_on_main(item_id, *args, **kwargs):
        assert get_ident() == main
        located.append(item_id)
        return locate(item_id, *args, **kwargs)

    monkeypatch.setattr(pipeline, "_reference_crops", prepare)
    monkeypatch.setattr(pipeline, "_locate", locate_on_main)
    monkeypatch.setattr(pipeline, "find_reference", find)
    rows = scene.run(video=[(n, [DESK]) for n in (30, 50, 90, 70)])
    assert prepared == located == [scene.target.id, other.id]
    assert calls == {"thermos": [90], "mug": [90, 70, 50]}
    assert [sg.item_id for sg in rows] == located
    assert [c.args[0].getpixel((0, 0))[0] for c in pipeline.save_evidence_image.call_args_list] == [90, 50]


def test_six_parallel_items_each_use_five_sequential_frames(scene, monkeypatch):
    for i in range(7):
        scene.item(f"Eşya {i}", f"item{i}")
    lock, first_six = Lock(), Barrier(6, timeout=5)
    active = peak = 0
    calls = defaultdict(list)
    budgets = []

    def find(image, name, refs):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(active, peak)
            calls[name].append(image.getpixel((0, 0))[0])
            budgets.append(vlm._budget.get())
            index = len(budgets)
        if index <= 6:
            first_six.wait()
        with lock:
            active -= 1
        return None

    monkeypatch.setattr(pipeline, "find_reference", find)
    assert scene.run(video=[(n, [DESK]) for n in (1, 6, 3, 2, 5, 4)]) == []
    assert peak == 6 and len(budgets) == 40 and len(calls) == 8
    assert budgets[0] is not None and all(b is budgets[0] for b in budgets)
    assert all(scores == [6, 5, 4, 3, 2] for scores in calls.values())


def test_parallel_deadline_blocks_followup_frames_and_fallback(scene, monkeypatch, caplog):
    scene.item("Kupa", "mug")
    scene.s.item_vlm_model = "eşya"
    scene.s.vlm_budget_seconds = 7
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(vlm, "time", SimpleNamespace(monotonic=lambda: clock.now))
    both = Barrier(2, timeout=5)
    calls = []

    def respond(*args, **kwargs):
        calls.append((kwargs["model"], kwargs["timeout"]))
        both.wait()
        clock.now = 7
        raise httpx.ReadTimeout("süre doldu")

    monkeypatch.setattr(vlm.cloud_ai, "chat_completion", respond)
    monkeypatch.setattr(pipeline, "find_reference", vlm.find_reference)
    assert scene.run(video=[(1, [DESK]), (2, [DESK])]) == []
    assert calls == [("eşya", 7)] * 2
    assert caplog.text.count("VLM süre bütçesi") == 1


def test_two_parallel_errors_disable_item_model_even_after_late_success(scene, monkeypatch, caplog):
    scene.item("Kupa", "mug")
    scene.item("Telefon", "phone")
    scene.s.item_vlm_model, scene.s.cloud_vlm_model = "eşya", "ana"
    first_three, fallbacks = Barrier(3, timeout=5), Barrier(2, timeout=5)
    switched = Event()
    calls = defaultdict(list)

    def respond(messages, **kwargs):
        name = messages[0]["content"][0]["text"].split()[-1].rstrip(".")
        calls[name].append(kwargs["model"])
        if kwargs["model"] == "eşya":
            first_three.wait()
            if name != "phone":
                raise httpx.ConnectError("erişilemiyor")
            assert switched.wait(5)
        elif name != "phone" and len(calls[name]) == 2:
            # İkinci hata da sayılana kadar ilk yedeği beklet. Geç gelen başarı bundan sonra dönsün.
            fallbacks.wait()
            assert vlm._item_disabled()
            switched.set()
        return '{"found":false}'

    monkeypatch.setattr(vlm.cloud_ai, "chat_completion", respond)
    monkeypatch.setattr(pipeline, "find_reference", vlm.find_reference)
    assert scene.run(video=[(3, [DESK]), (1, [DESK]), (2, [DESK])]) == []
    assert calls["thermos"] == calls["mug"] == ["eşya", "ana", "ana", "ana"]
    assert calls["phone"] == ["eşya", "ana", "ana"]
    assert caplog.text.count("art arda iki kez") == 1


def test_job_timeout_interrupts_wait_for_earlier_item_and_cancels_rest(scene, monkeypatch):
    for i in range(8):
        scene.item(f"Eşya {i}", f"item{i}")
    started, release, finished = Event(), Event(), Event()
    error = pipeline.JobTimeoutException("iş süresi doldu")
    calls = []

    def find(image, name, refs):
        calls.append(name)
        if name == "thermos":
            started.set()
            release.wait(5)
            finished.set()
        elif name == "item0":
            assert started.wait(5)
            raise error
        return None

    monkeypatch.setattr(pipeline, "find_reference", find)
    try:
        with pytest.raises(pipeline.JobTimeoutException) as caught:
            scene.run(video=[(2, [DESK]), (1, [DESK])])
        assert caught.value is error and not finished.is_set()
        assert "item7" not in calls
    finally:
        release.set()
    assert finished.wait(5)
    assert calls.count("thermos") == 1

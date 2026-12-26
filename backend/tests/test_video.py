"""Yerel video hattı. FFmpeg, GPU, Redis ve Ollama gerektirmez."""

from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import numpy as np
import pytest
from PIL import Image, ImageFilter

from app import jobs, main
from app.config import Settings
from app.db import get_session
from app.models import (
    Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting, Stack, StackMember,
)
from app.spatial import Box
from app.worker import pipeline, video
from app.worker.vision import Detection


def _pattern(contrast=255, size=32):
    grid = np.indices((size, size)).sum(axis=0) % 2
    return Image.fromarray((grid * contrast).astype(np.uint8)).convert("RGB")


def test_sharpness_laplacian_and_resize():
    # Dama deseninde Laplasyen eşit sayıda -1020 ve +1020 değeri alır.
    image = _pattern()
    assert video.sharpness_score(image) == pytest.approx(1020 ** 2)
    assert video.sharpness_score(image.filter(ImageFilter.GaussianBlur(2))) < video.sharpness_score(image)
    large = _pattern(size=640)
    assert video.sharpness_score(large) < 1
    assert large.size == (640, 640)


@pytest.mark.parametrize("size", [(1, 7), (7, 2), (30, 40)])
def test_sharpness_small_or_flat(size):
    assert video.sharpness_score(Image.new("RGB", size, "gray")) == 0.0


def test_signature_and_distance():
    white = video.frame_signature(Image.new("RGB", (100, 50), "white"))
    assert white.shape == (32, 32) and white.dtype == np.float32
    assert video.frame_distance(white, white) == 0
    assert video.frame_distance(white, np.zeros_like(white)) == 1
    sig = video.frame_signature(_pattern(128), size=32)
    assert video.frame_distance(sig, np.zeros_like(sig)) == pytest.approx(64 / 255)
    assert video.frame_signature(_pattern(), size=8).shape == (8, 8)


def test_select_keyframes_rejects_blur_and_prefers_sharp_duplicate():
    sharp = _pattern()
    blurry = sharp.filter(ImageFilter.GaussianBlur(2))
    assert video.select_keyframes([blurry, sharp], min_diff=0) == [1]
    assert video.select_keyframes([_pattern(240), sharp, sharp.copy()]) == [1]
    assert video.select_keyframes([sharp], min_sharpness_ratio=2) == [0]


@pytest.mark.parametrize("count, expected", [(4, [2]), (5, [1, 2, 4])])
def test_select_keyframes_limits_sharp_outlier_from_five_frames(monkeypatch, count, expected):
    # Tek ayrıntılı kare en yüksek puana göre eşiği 362'ye çıkarır.
    scores = [13.8, 351.1, 1034.3, 165.1, 345.0]
    frames = [Image.new("L", (32, 32), i * 50) for i in range(count)]
    monkeypatch.setattr(video, "sharpness_score", Mock(side_effect=scores))
    assert video.select_keyframes(frames) == expected


@pytest.mark.parametrize("flat_count", [9, 10])
def test_select_keyframes_single_sharp_frame(flat_count):
    # Doğrusal ara değerleme nedeniyle 90. yüzdelik 9 düz karede pozitif, 10'da sıfırdır.
    frames = [Image.new("L", (32, 32)) for _ in range(flat_count)] + [_pattern()]
    assert video.select_keyframes(frames) == [flat_count]


def test_select_keyframes_limit_chronology_and_nonadjacent_duplicates():
    images = [_pattern(100), _pattern(200), _pattern(255), _pattern(200)]
    assert video.select_keyframes(images, min_sharpness_ratio=0) == [0, 1, 2]
    assert video.select_keyframes(images, max_frames=2, min_sharpness_ratio=0) == [1, 2]
    assert video.select_keyframes(images, max_frames=0) == []
    assert video.select_keyframes([]) == []


def test_select_uniform_frames():
    frames = [Image.new("L", (8, 8), value) for value in [0, 10, 255, 0, 128]]
    assert video.select_keyframes(frames) == [0, 2, 4]
    assert video.select_keyframes(frames, min_diff=1) == [0, 2]


@pytest.mark.parametrize("mode", ["ok", "empty", "error", "corrupt"])
def test_extract_keyframes_and_cleanup(monkeypatch, tmp_path, mode):
    path = tmp_path / "oda çekimi.mp4"
    path.touch()
    directories = []

    def run(cmd, **kwargs):
        dest = Path(cmd[-1])
        directories.append(dest.parent)
        assert cmd[:-1] == [
            "ffmpeg", "-nostdin", "-i", str(path), "-vf", "fps=1.5", "-frames:v", "4", "-q:v", "2",
        ]
        assert dest.name == "frame_%04d.jpg"
        if mode == "corrupt":
            dest.with_name("frame_0001.jpg").write_bytes(b"bozuk")
        elif mode != "empty":
            for i, gray in [(3, 255), (1, 0), (2, 8), (4, 128)]:
                Image.new("L", (32, 32), gray).save(dest.with_name(f"frame_{i:04d}.jpg"))
        return SimpleNamespace(returncode=int(mode == "error"))

    monkeypatch.setattr(video.subprocess, "run", run)
    options = dict(fps=1.5, max_candidates=4, max_frames=2, min_diff=0.1)
    if mode == "error":
        with pytest.raises(RuntimeError, match="^video kareleri çıkarılamadı$"):
            video.extract_keyframes(path, **options)
    elif mode == "corrupt":
        with pytest.raises(OSError):
            video.extract_keyframes(path, **options)
    else:
        images = video.extract_keyframes(str(path), **options)
        expected = [] if mode == "empty" else [(0, 0, 0), (255, 255, 255)]
        assert [image.getpixel((0, 0)) for image in images] == expected
    assert len(directories) == 1 and not directories[0].exists()
    assert path.exists()


def test_extract_missing_file(tmp_path, monkeypatch):
    run = Mock()
    monkeypatch.setattr(video.subprocess, "run", run)
    with pytest.raises(FileNotFoundError):
        video.extract_keyframes(tmp_path / "yok.mp4")
    run.assert_not_called()


def _sighting(item=1, anchor=1, relation=Relation.on, confidence=0.5, **detail):
    return Sighting(item_id=item, anchor_id=anchor, relation=relation, confidence=confidence, detail=detail)


def test_consolidate_majority_best_confidence_and_metadata():
    best = _sighting(confidence=0.6, source="vlm")
    rows = video.consolidate_video_sightings([
        [_sighting(3), _sighting(confidence=0.3), _sighting(2, relation=None)],
        [_sighting(anchor=2, confidence=1.0), _sighting(3, relation=None)],
        [best],
        [],
    ])
    assert [sg.item_id for sg in rows] == [1, 3]
    assert rows[0] is best
    assert best.detail == {"source": "vlm", "video_frames": 2, "video_total_frames": 4}
    assert rows[1].detail == {"video_frames": 1, "video_total_frames": 4}
    assert video.consolidate_video_sightings([]) == []


@pytest.mark.parametrize("conflict", [
    {"anchor": 2}, {"relation": Relation.under}, {"shelf_level": 1}, {"stack_position": 2}, {"stack_size": 3},
])
def test_consolidate_conflicting_votes_rejected_even_with_higher_confidence(conflict, caplog):
    rows = video.consolidate_video_sightings([
        [_sighting(), _sighting(2)], [_sighting(confidence=0.99, **conflict)],
    ])
    assert [sg.item_id for sg in rows] == [2]
    assert "eşit oy" in caplog.text


@pytest.fixture
def room(db_session):
    room = Room(id=1, name="oda")
    db_session.add(room)
    db_session.commit()
    return room


@pytest.fixture
def worker(db_session, monkeypatch, room):
    settings = Settings(
        _env_file=None, max_image_side=200, support_prompts=["keyboard"], distractor_prompts=[], vlm_enabled=True,
    )
    obs = Observation(room_id=room.id, source=ObservationSource.video, image_path="oda.mp4")
    db_session.add(obs)
    db_session.commit()
    v = Mock()
    v.depth_map.return_value = None
    extract = Mock(return_value=[Image.new("RGB", (400, 240)) for _ in range(3)])
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)
    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    monkeypatch.setattr(pipeline, "gpu_lock", Mock(return_value=nullcontext()))
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "extract_keyframes", extract)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", Mock())
    monkeypatch.setattr(pipeline, "ask_on", Mock(return_value=True))
    monkeypatch.setattr(pipeline, "read_book_spines", Mock(return_value=[]))
    return obs, v, extract, settings


def test_video_batches_models_then_vlm_and_saves_once(worker, db_session):
    obs, v, extract, settings = worker
    shelf = Anchor(room_id=obs.room_id, name="kitaplık", detector_prompt="bookshelf", shelf_levels=1)
    desk = Anchor(room_id=obs.room_id, name="masa", detector_prompt="desk")
    phone = Item(name="telefon", detector_prompt="phone")
    cup = Item(name="kupa", detector_prompt="cup")
    book = Item(name="Devlet", detector_prompt="book")
    vector = [1.0] + [0.0] * (settings.embed_dim - 1)
    phone.references.append(ItemReference(image_path="ref.jpg", embedding=vector))
    db_session.add_all([shelf, desk, phone, cup, book])
    db_session.commit()

    events_log = Mock()
    events_log.attach_mock(pipeline.unload_ollama_if_loaded, "ollama")
    events_log.attach_mock(v, "vision")
    events_log.attach_mock(pipeline.ask_on, "ask")
    events_log.attach_mock(pipeline.read_book_spines, "read")

    def detect(image, prompts, *, imgsz=None):
        assert image.size == (200, 120)
        if "carpet" in prompts:
            assert imgsz == 640 and prompts == ["carpet", "desk", "rug"]
            return [Detection("desk", Box(0, 50, 75, 100), 0.9)]
        if imgsz is not None:
            assert imgsz == 640 and prompts == ["bookshelf"]
            return [Detection("bookshelf", Box(80, 0, 200, 120), 0.8)]
        if prompts == ["keyboard"]:
            return []
        assert set(prompts) == {"desk", "bookshelf", "phone", "cup", "book", "books"}
        return [
            Detection("bookshelf", Box(80, 0, 200, 60), 0.9),
            Detection("desk", Box(0, 50, 75, 100), 0.9),
            Detection("phone", Box(5, 30, 25, 55), 0.7),
            Detection("cup", Box(30, 50, 50, 95), 0.8),
        ]

    v.detect.side_effect = detect
    v.depth_map.return_value = np.ones((120, 200), dtype=np.float32)
    v.embed.return_value = [vector]
    pipeline.read_book_spines.return_value = ["Devlet"]
    pipeline.process_observation(obs.id)
    assert obs.status == "done"
    pipeline.gpu_lock.assert_called_once_with(timeout=pipeline.OBSERVATION_LOCK_TTL)
    extract.assert_called_once_with(
        "oda.mp4", fps=settings.video_sample_fps, max_candidates=settings.video_max_candidates,
        max_frames=settings.video_max_frames, min_diff=settings.video_min_frame_diff,
        min_sharpness_ratio=settings.video_min_sharpness_ratio,
    )
    events = [call[0] for call in events_log.mock_calls]
    assert events == (
        ["ollama"] + ["vision.detect"] * 12 + ["vision.unload_detector"]
        + ["vision.depth_map"] * 3 + ["vision.unload_depth"]
        + ["vision.embed"] * 3 + ["vision.unload"] + ["ask"] * 2 + ["read"] * 3  # kupa yalnızca en net iki karede sorulur
    )
    assert [(c.args[1], c.kwargs) for c in v.detect.call_args_list] == [
        (["book", "books", "bookshelf", "cup", "desk", "phone"], {}),
        (["keyboard"], {}),
        (["carpet", "desk", "rug"], {"imgsz": 640}),
        (["bookshelf"], {"imgsz": 640}),
    ] * 3
    assert all(call.args[0][0].size == (40, 50) for call in v.embed.call_args_list)
    rows = db_session.query(Sighting).order_by(Sighting.item_id).all()
    assert [sg.item_id for sg in rows] == sorted([phone.id, cup.id, book.id])
    assert all(sg.observation_id == obs.id and sg.detail["video_total_frames"] == 3 for sg in rows)
    found = {sg.item_id: sg for sg in rows}
    assert {item_id: sg.detail["video_frames"] for item_id, sg in found.items()} == {phone.id: 3, cup.id: 2, book.id: 3}
    assert found[phone.id].bbox == [10, 60, 50, 110]
    assert found[phone.id].detail["match_distance"] == 0
    assert found[cup.id].detail["source"] == "vlm" and found[cup.id].anchor_id == desk.id
    assert found[book.id].relation == Relation.inside and found[book.id].anchor_id == shelf.id
    assert found[book.id].bbox == [160, 0, 400, 240]


def test_video_spines_only_three_largest_regions_preferring_sharp_frames(worker, db_session, monkeypatch):
    obs, v, extract, settings = worker
    settings.support_prompts = []
    db_session.add_all([
        Anchor(room_id=obs.room_id, name="kitaplık", detector_prompt="bookshelf", shelf_levels=2),
        Anchor(room_id=obs.room_id, name="masa", detector_prompt="desk"),
        Item(name="Devlet", detector_prompt="book"),
    ])
    db_session.commit()
    # 1 ve 4 eşit alanlı, 4 daha net. 2'de raftaki kitap alanı ikinci kez sayılmamalı.
    images = [Image.new("RGB", (100, 100)) for _ in range(6)]
    images[4] = _pattern(size=100)
    extract.return_value = images
    desk = Detection("desk", Box(0, 40, 100, 100), 0.9)
    shelf = Detection("bookshelf", Box(0, 10, 70, 90), 0.8)
    books = Detection("books", Box(0, 5, 50, 95), 0.8)
    main = [
        [desk], [desk, books], [shelf, Detection("books", shelf.box, 0.8)],
        [desk, Detection("books", Box(0, 5, 80, 95), 0.9)], [desk, books], [],
    ]
    v.detect.side_effect = [result for frame in main for result in (frame, [])]
    read = Mock(return_value=[])
    monkeypatch.setattr(pipeline, "_read_book_spines", read)
    pipeline._process_video(db_session, obs)
    assert [c.kwargs for c in v.detect.call_args_list] == [{}, {"imgsz": 640}] * len(images)
    assert v.depth_map.call_count == 5
    v.unload.assert_called_once()
    assert [id(call.args[0]) for call in read.call_args_list] == [id(images[i]) for i in [3, 2, 4]]


@pytest.mark.parametrize("enabled, titles", [(False, []), (True, []), (True, ["Nutuk"])])
def test_video_unreferenced_book_needs_spine(worker, db_session, enabled, titles):
    obs, v, _, settings = worker
    settings.vlm_enabled = enabled
    settings.support_prompts = []
    desk = Anchor(room_id=obs.room_id, name="masa", detector_prompt="desk")
    book = Item(name="Nutuk", detector_prompt="book")
    db_session.add_all([desk, book])
    db_session.commit()
    v.detect.return_value = [
        Detection("desk", Box(0, 50, 100, 100), 0.9),
        Detection("book", Box(10, 40, 60, 55), 0.8),
    ]
    pipeline.read_book_spines.return_value = titles
    pipeline._process_video(db_session, obs)
    db_session.commit()

    assert pipeline.read_book_spines.call_count == (3 if enabled else 0)
    if not titles:
        assert db_session.query(Sighting).count() == 0
        return
    sg = db_session.query(Sighting).one()
    assert (sg.item_id, sg.anchor_id, sg.relation) == (book.id, desk.id, Relation.on)
    assert sg.detail == {"source": "vlm_spine", "video_frames": 3, "video_total_frames": 3}


def test_video_stack_without_vlm_counts_empty_frames(worker, db_session):
    obs, v, extract, settings = worker
    settings.vlm_enabled = False
    settings.support_prompts = []
    stack = Stack(name="yığın")
    for position, name in enumerate(["Oblomov", "Devlet"], 1):
        stack.members.append(StackMember(item=Item(name=name, detector_prompt="book"), position=position))
    db_session.add_all([stack, Anchor(room_id=obs.room_id, name="raf", detector_prompt="shelf", shelf_levels=2)])
    db_session.commit()
    detections = [
        Detection("shelf", Box(0, 5, 150, 115), 0.9),
        Detection("book", Box(10, 90, 60, 100), 0.8),
        Detection("book", Box(10, 80, 60, 90), 0.7),
    ]
    v.detect.side_effect = [detections, [], detections]
    pipeline._process_video(db_session, obs)
    db_session.commit()
    rows = db_session.query(Sighting).all()
    assert len(rows) == 2
    assert {sg.detail["stack_position"] for sg in rows} == {1, 2}
    assert all(sg.stack_id == stack.id and sg.detail["stack_size"] == 2 and sg.detail["shelf_level"] == 1
               and sg.detail["video_frames"] == 2 and sg.detail["video_total_frames"] == 3 for sg in rows)
    v.unload.assert_called_once()
    pipeline.ask_on.assert_not_called()
    pipeline.read_book_spines.assert_not_called()


def test_video_no_frames_fails_before_gpu(worker, db_session):
    obs, v, extract, _ = worker
    extract.return_value = []
    with pytest.raises(RuntimeError, match="^videodan okunabilir kare çıkarılamadı$"):
        pipeline.process_observation(obs.id)
    assert obs.status == "failed" and "okunabilir kare" in obs.error
    v.detect.assert_not_called()
    pipeline.unload_ollama_if_loaded.assert_not_called()
    assert db_session.query(Sighting).count() == 0


def test_video_model_failure_releases_vram(worker, db_session):
    obs, v, _, _ = worker
    v.detect.side_effect = RuntimeError("tespit hatası")
    with pytest.raises(RuntimeError, match="tespit hatası"):
        pipeline.process_observation(obs.id)
    assert obs.status == "failed"
    v.unload.assert_called_once()
    v.depth_map.assert_not_called()
    assert db_session.query(Sighting).count() == 0


def test_photo_still_uses_single_image_without_video_metadata(worker, db_session, monkeypatch):
    obs, v, extract, settings = worker
    obs.source, obs.image_path = ObservationSource.photo, "oda.jpg"
    settings.support_prompts = []
    settings.vlm_enabled = False
    settings.unload_models_after_job = True
    db_session.add_all([
        Anchor(room_id=obs.room_id, name="masa", detector_prompt="desk"),
        Item(name="telefon", detector_prompt="phone"),
    ])
    db_session.commit()
    monkeypatch.setattr(pipeline, "open_image", Mock(return_value=Image.new("RGB", (200, 120))))
    v.detect.return_value = [
        Detection("desk", Box(0, 50, 100, 100), 0.9),
        Detection("phone", Box(10, 30, 30, 55), 0.8),
    ]
    pipeline.process_observation(obs.id)
    assert obs.status == "done"
    extract.assert_not_called()
    pipeline.open_image.assert_called_once_with("oda.jpg")
    pipeline.gpu_lock.assert_called_once_with(timeout=pipeline.OBSERVATION_LOCK_TTL)
    assert [call[0] for call in v.method_calls] == [
        "detect", "detect", "unload_detector", "depth_map", "unload_depth", "unload",
    ]
    assert [(c.args[1], c.kwargs) for c in v.detect.call_args_list] == [
        (["desk", "phone"], {}), (["carpet", "desk", "rug"], {"imgsz": 640}),
    ]
    sg = db_session.query(Sighting).one()
    assert sg.relation == Relation.on and sg.detail == {} and sg.confidence == pytest.approx(0.56)


def test_observation_queue_timeout(monkeypatch):
    queue = Mock()
    monkeypatch.setattr(jobs, "queue", lambda: queue)
    jobs.enqueue_observation(17)
    queue.enqueue.assert_called_once_with("app.worker.pipeline.process_observation", 17, job_timeout=900)


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(db_session, tmp_path, monkeypatch, room):
    settings = Settings(_env_file=None, media_dir=str(tmp_path))
    monkeypatch.setattr(main, "get_settings", lambda: settings)
    monkeypatch.setattr(jobs, "enqueue_observation", Mock())
    monkeypatch.setitem(main.app.dependency_overrides, get_session, lambda: db_session)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://localhost") as api:
        yield api


async def _upload(client, name="oda.mp4", mime="video/mp4", room_id=1, data=b"video", **form):
    return await client.post("/observations/video", data={"room_id": room_id, **form}, files={"video": (name, data, mime)})


@pytest.mark.anyio
class TestVideoAPI:
    @pytest.mark.parametrize("name,mime,suffix", [
        ("oda.MP4", "application/octet-stream", ".mp4"),
        ("blob", "video/mp4", ".mp4"),
        ("blob", "video/quicktime", ".mov"),
        ("blob", "video/webm; codecs=vp9", ".webm"),
        ("blob", "video/x-matroska", ".mkv"),
        ("blob", "video/x-msvideo", ".avi"),
        ("blob", "video/x-m4v", ".m4v"),
    ])
    async def test_upload(self, client, db_session, tmp_path, name, mime, suffix):
        assert main.get_settings().video_max_upload_bytes == 100 * 1024 * 1024
        result = await _upload(client, name, mime)
        assert result.status_code == 200, result.text
        obs = db_session.query(Observation).one()
        assert obs.id == result.json()["id"] and obs.source == ObservationSource.video
        assert result.json()["room_id"] == 1 and result.json()["status"] == "queued"
        path = Path(obs.image_path)
        assert path.parent == tmp_path / "observations" and path.suffix == suffix
        assert path.read_bytes() == b"video"
        jobs.enqueue_observation.assert_called_once_with(obs.id)
        current = (await client.get(f"/observations/{obs.id}")).json()
        assert current["id"] == obs.id and current["status"] == "queued" and current["error"] is None
        assert current["large_local_model"] is False

    async def test_upload_keeps_local_model_choice(self, client, db_session):
        assert (await _upload(client, large_model="true")).json()["large_local_model"] is True

    async def test_missing_room(self, client, tmp_path):
        result = await _upload(client, room_id=2)
        assert result.status_code == 404 and result.json()["detail"] == "oda yok"
        jobs.enqueue_observation.assert_not_called()
        assert not list(tmp_path.rglob("*"))

    @pytest.mark.parametrize("name,mime", [("oda.mp4.exe", "video/mp4"), ("blob", "image/png")])
    async def test_invalid_type(self, client, tmp_path, name, mime):
        result = await _upload(client, name, mime)
        assert result.status_code == 400
        jobs.enqueue_observation.assert_not_called()
        assert not list(tmp_path.rglob("*"))

    async def test_limit_and_partial_cleanup(self, client, db_session, tmp_path):
        main.get_settings().video_max_upload_bytes = 1024 * 1024
        result = await _upload(client, data=b"x" * (1024 * 1024 + 1))
        assert result.status_code == 413 and result.json()["detail"] == "dosya 1 MB sınırını aşıyor"
        assert not list((tmp_path / "observations").iterdir())
        assert db_session.query(Observation).count() == 0
        jobs.enqueue_observation.assert_not_called()

    async def test_failed_commit_rolls_back_and_removes_video(self, client, db_session, monkeypatch, tmp_path):
        def fail():
            db_session.flush()
            assert Path(db_session.query(Observation).one().image_path).is_file()
            raise RuntimeError("kayıt hatası")

        monkeypatch.setattr(db_session, "commit", fail)
        with pytest.raises(RuntimeError, match="kayıt hatası"):
            await _upload(client)
        assert db_session.query(Observation).count() == 0
        assert not list((tmp_path / "observations").iterdir())
        jobs.enqueue_observation.assert_not_called()

    async def test_upload_to_sightings(self, client, worker, db_session):
        _, v, _, settings = worker
        settings.support_prompts = []
        db_session.add_all([
            Anchor(room_id=1, name="masa", detector_prompt="desk"),
            Item(name="telefon", detector_prompt="phone"),
        ])
        db_session.commit()
        v.detect.side_effect = [
            [Detection("desk", Box(0, 50, 100, 100), 0.9), Detection("phone", Box(10, 30, 30, 55), 0.8)], [],
            [Detection("desk", Box(0, 50, 100, 100), 0.9), Detection("phone", Box(10, 30, 30, 55), 0.9)], [],
            [], [],
        ]
        obs_id = (await _upload(client)).json()["id"]
        pipeline.process_observation(obs_id)
        assert [c.kwargs for c in v.detect.call_args_list] == [{}, {"imgsz": 640}] * 3
        assert (await client.get(f"/observations/{obs_id}")).json()["status"] == "done"
        rows = (await client.get(f"/observations/{obs_id}/sightings")).json()
        assert len(rows) == 1 and rows[0]["text"] == "masa üstünde"
        assert rows[0]["detail"] == {"video_frames": 2, "video_total_frames": 3}


def test_video_web_controls(web):
    scan, api, detail = web("scans"), web("api"), web("scan")
    assert 'accept: photos + "," + videos' in scan and "drop.ondrop" in scan
    assert scan.index("scanUpload(file.files[0]") < scan.index("await ctx.api(path, body)")
    assert 'video ? "/observations/video" : "/observations"' in api
    assert 'body.append(video ? "video" : "image", file)' in api
    assert "video_max_upload_bytes" in api and "max_upload_bytes" in api
    assert "attempts = 450" in api and "i < attempts" in api and "zaman aşımına uğradı" in api
    assert "scans_only=true" in scan and "poll(" in scan and "poll(" in detail
    assert "`/observations/${ctx.id}`" in detail and 'ctx.api(path + "/sightings")' in detail
    assert "obs.stalled" in scan and "Yarıda kalmış" in scan


def test_sample_frames_decodes_once_for_every_rate(monkeypatch, tmp_path):
    path = tmp_path / "oda.mp4"
    path.touch()
    calls = []

    def run(cmd, **kwargs):
        calls.append(cmd)
        first, second = Path(cmd[10]), Path(cmd[17])
        assert cmd == [
            "ffmpeg", "-nostdin", "-i", str(path),
            "-vf", "fps=2.0", "-frames:v", "60", "-q:v", "2", str(first),
            "-vf", "fps=4", "-frames:v", "120", "-q:v", "2", str(second),
        ]
        for dest, count in ((first, 2), (second, 3)):
            for i in range(count):
                Image.new("L", (8, 8), i).save(dest.with_name(f"frame_{i + 1:04d}.jpg"))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(video.subprocess, "run", run)
    with video.sample_frames(path, (2.0, 60), (4, 120)) as (keys, speech):
        assert [len(keys), len(speech)] == [2, 3] and keys[0].parent != speech[0].parent
        images = video.extract_keyframes(path, fps=2.0, min_diff=0, paths=keys)
        assert [image.info["video_frame"] for image in images] == keys
        assert [image.info["video_time"] for image in images] == [0, .5]
    assert len(calls) == 1 and not keys[0].parent.exists()


OPTIONS = {"fps": 2.0, "max_candidates": 60, "max_frames": 10, "min_diff": .08, "min_sharpness_ratio": .35}


def _stored(tmp_path, options=OPTIONS):
    frames = []
    for color in ("red", "blue"):
        stream = BytesIO()
        Image.new("RGB", (64, 48), color).save(stream, "JPEG")
        frames.append(stream.getvalue())
    video.save_keyframes(tmp_path / "oda.frames", frames, options)
    return frames


def test_stored_keyframes_are_exact_and_used_once(tmp_path):
    frames = _stored(tmp_path)
    images = video.take_keyframes(tmp_path / "oda.mp4", dict(OPTIONS))
    for image, data in zip(images, frames, strict=True):
        with Image.open(BytesIO(data)) as original:
            assert image.tobytes() == original.convert("RGB").tobytes()
    assert not (tmp_path / "oda.frames").exists()
    assert video.take_keyframes(tmp_path / "oda.mp4", OPTIONS) is None


@pytest.mark.parametrize("change", [{"fps": 1.0}, {"max_frames": 12}, {"min_diff": .1}])
def test_stored_keyframes_are_dropped_when_settings_change(tmp_path, change):
    _stored(tmp_path)
    assert video.take_keyframes(tmp_path / "oda.mp4", OPTIONS | change) is None
    assert not (tmp_path / "oda.frames").exists()


@pytest.mark.parametrize("broken", ["archive", "image", "empty"])
def test_broken_stored_keyframes_fall_back_to_video(tmp_path, caplog, broken):
    if broken == "archive":
        (tmp_path / "oda.frames").write_bytes(b"bozuk")
    else:
        video.save_keyframes(tmp_path / "oda.frames", [b"bozuk"] if broken == "image" else [], OPTIONS)
    assert video.take_keyframes(tmp_path / "oda.mp4", OPTIONS) is None
    assert not (tmp_path / "oda.frames").exists()
    assert ("okunamadı" in caplog.text) == (broken != "empty") and str(tmp_path) not in caplog.text


def test_job_timeout_is_not_swallowed_while_reading_stored_keyframes(tmp_path, monkeypatch):
    _stored(tmp_path)
    monkeypatch.setattr(video, "open_image", Mock(side_effect=video.JobTimeoutException("süre")))
    with pytest.raises(video.JobTimeoutException):
        video.take_keyframes(tmp_path / "oda.mp4", OPTIONS)
    assert not (tmp_path / "oda.frames").exists()


def test_scan_opens_video_only_without_stored_keyframes(tmp_path, monkeypatch):
    settings = Settings()
    _stored(tmp_path, video.keyframe_options(settings))
    decoded = [Image.new("RGB", (8, 8))]
    extract = Mock(return_value=decoded)
    monkeypatch.setattr(pipeline, "extract_keyframes", extract)
    obs = SimpleNamespace(image_path=str(tmp_path / "oda.mp4"))
    assert [image.size for image in pipeline._extract_frames(obs, settings)] == [(64, 48)] * 2
    extract.assert_not_called()
    assert pipeline._extract_frames(obs, settings) is decoded
    extract.assert_called_once_with(obs.image_path, **video.keyframe_options(settings))

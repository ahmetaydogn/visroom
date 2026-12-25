"""Fotoğraf veya videodan oda kurulumu. Gerçek sağlayıcı, Redis, GPU veya kalıcı veritabanı kullanılmaz."""

import json
import re
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock
from zipfile import ZipFile

import pytest
from PIL import Image
from redis.exceptions import RedisError
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Using .httpx. with .starlette.testclient.")
    from fastapi.testclient import TestClient

from app import cloud_ai, drafts, jobs, main, oda_kur_dene, room_setup
from app.config import get_settings
from app.db import get_session
from app.kinds import ANCHOR_KINDS, ITEM_KINDS, SURFACE_KINDS, TWIN_KINDS, Kind, anchor_entries, can_add_anchor
from app.medya_temizle import cleanup_media
from app.models import Anchor, Item, ItemReference, Observation, ObservationSource, Room
from app.spatial import Box
from app.worker import discovery, pipeline, video, vlm
from app.worker.discovery import PhotoDetections, select_suggestions
from app.worker.vision import Detection


@pytest.mark.parametrize("variable,kinds", [("itemKinds", ITEM_KINDS), ("anchorKinds", ANCHOR_KINDS),
                                              ("surfaceKinds", SURFACE_KINDS)])
def test_kind_dictionary(web, variable, kinds):
    js = web("places").split(f"export const {variable} = [")[1].split("];")[0]
    rows = [json.loads(line.strip().rstrip(",")) for line in js.splitlines() if line.strip().startswith("[")]
    assert [row[:3] for row in rows] == [[k.name, k.detector_prompt, k.type] for k in kinds]
    assert len({k.type for k in kinds}) == len(kinds)


def det(prompt, conf=.8, x=100, y=100, size=100):
    return Detection(prompt, Box(x, y, x + size, y + size), conf)


def frame(*detections):
    return PhotoDetections(1000, 800, list(detections))


def test_one_anchor_per_kind_best_frame_and_no_overlapping_kinds():
    results = select_suggestions([
        frame(det("desk"), det("table", .9), det("nightstand", .7), det("table", .4, 500)),
        frame(det("desk", .95), det("chair", .8, 500)),
    ])
    desk, chair = results
    assert desk.type == "desk" and desk.seen_count == 2 and desk.photo_index == 1
    assert desk.seen_photo_index == 0
    assert desk.detector_prompt == "desk, table" and desk.confidence == .95
    assert chair.seen_count == 1 and chair.selected


def test_anchor_count_is_per_photo_after_deduplication():
    single = frame(det("chair"), det("chair", x=101))
    pair = frame(det("chair"), det("chair", x=500))
    assert select_suggestions([single, single])[0].seen_count == 1
    assert select_suggestions([single, pair, pair])[0].seen_count == 2


def test_bottle_name_uses_matching_word_and_keeps_prompt():
    rows = select_suggestions([frame(det("bottle", .9), det("thermos", .8, 300), det("water bottle", .7, 500))])
    assert [(s.matched_prompt, s.name) for s in rows] == [
        ("bottle", "Su şişesi"), ("thermos", "Termos"), ("water bottle", "Su şişesi 2"),
    ]
    assert all(s.detector_prompt == "thermos, bottle, water bottle" for s in rows)


def test_items_deduped_then_most_boxes_then_top_three():
    results = select_suggestions([
        frame(det("thermos", .99), det("bottle", .97), det("water bottle", .96), det("bottle", .95)),
        frame(det("bottle", .55), det("cup", .4), det("thermos", .45, 300),
              det("water bottle", .75, 500), det("bottle", .85, 700)),
    ])
    assert [s.confidence for s in results] == [.85, .75, .55]
    assert all(s.photo_index == 1 and s.detector_prompt == "thermos, bottle, water bottle" for s in results)
    assert len({s.key for s in results}) == len({s.name for s in results}) == 3
    assert discovery.prompt_owners((Kind("A", "bottle, flask", "a"), Kind("B", "thermos, bottle", "b"))) == {
        "bottle": Kind("A", "bottle, flask", "a"), "flask": Kind("A", "bottle, flask", "a"),
    }


def test_item_frame_count_stops_at_three_but_furniture_count_does_not():
    def scene(count, score):
        return frame(*(det(prompt, score, 50 + i * 160, y) for i in range(count)
                       for prompt, y in (("bottle", 100), ("chair", 300))))

    chair, *bottles = select_suggestions([scene(5, .4), scene(3, .92), scene(2, .99)])
    assert chair.photo_index == 2 and chair.seen_count == 5 and chair.seen_photo_index == 0
    assert [(b.photo_index, b.confidence, b.seen_photo_index) for b in bottles] == [(1, .92, None)] * 3


def test_exclusions_and_existing_inventory():
    for word in ("keyboard", "lamp", "monitor", "person", "book"):
        assert word in discovery.PROMPTS and select_suggestions([frame(det(word))]) == []
    results = select_suggestions([frame(det("table"), det("bottle", x=400))], ("desk",),
                                 ((4, "Matara", "flask, BOTTLE", 0), (8, "Termos", "thermos", 3),
                                  (9, "Bardak", "cup", 1)))
    assert len(results) == 1 and results[0].similar_items == [
        drafts.SimilarItem(id=4, name="Matara", reference_count=0),
        drafts.SimilarItem(id=8, name="Termos", reference_count=3),
    ]
    assert not results[0].selected


@pytest.mark.parametrize("d,selected", [
    (det("cup", .349), None), (det("cup", .35), False), (det("cup", .499), False),
    (det("cup", .50), True), (det("cup", .9, y=0), False), (det("cup", .9, x=900), False),
    (det("cup", .9, size=5), False), (det("desk", .9, y=700), True),
    (det("bed", .5, x=0), True), (det("bookshelf", .4, y=0), True),
    (det("cup", .5, x=20), False), (det("cup", .5, x=21), True),
    (Detection("cup", Box(100, 100, 140, 120), .5), True),
    (Detection("cup", Box(100, 100, 139, 120), .5), False),
])
def test_preselection(d, selected):
    rows = select_suggestions([frame(d)])
    if selected is None:
        assert not rows
    else:
        assert rows[0].selected is selected


@pytest.mark.parametrize("prompt,kind,minimum,preselect", [
    ("bookshelf", "shelf", .25, .40), ("shelving unit", "shelf", .25, .40),
    ("sofa", "sofa", .30, .50), ("couch", "sofa", .30, .50),
    ("tv stand", "tvstand", .30, None), ("tv cabinet", "tvstand", .30, None),
    ("closet", "wardrobe", .40, None), ("wardrobe", "wardrobe", .40, None),
    ("stool", "stool", .35, .50), ("coffee table", "coffeetable", .35, .50),
])
def test_kind_thresholds(prompt, kind, minimum, preselect):
    def suggestions(score):
        return select_suggestions([frame(det(prompt, score))])

    assert not suggestions(minimum - .001)
    row, = suggestions(minimum)
    assert row.type == kind and row.matched_prompt == prompt and not row.selected
    if preselect is None:
        assert not suggestions(1.0)[0].selected
    else:
        assert not suggestions(preselect - .001)[0].selected
        assert suggestions(preselect)[0].selected


def test_discovery_prompts_and_filter_before_deduplication():
    assert not {"shelf", "media console"}.intersection(discovery.PROMPTS)
    assert discovery.ANCHORS["bookshelf"].detector_prompt == "bookshelf, shelving unit"
    assert discovery.ANCHORS["tv stand"].detector_prompt == "tv stand, tv cabinet"
    assert discovery.ANCHORS["wardrobe"].detector_prompt == "closet, wardrobe"
    row, = select_suggestions([frame(det("closet", .39), det("shelving unit", .27))])
    assert row.type == "shelf"


def jpeg():
    buf = BytesIO()
    exif = Image.Exif()
    exif[274] = 6
    exif[36867] = "2022:03:04 15:06:07"
    Image.new("RGB", (1200, 1600), "orange").save(buf, "JPEG", exif=exif)
    return buf.getvalue()


@pytest.fixture
def api(db_session, monkeypatch):
    settings = get_settings()
    settings.max_image_side = 800
    settings.timezone = "Europe/Istanbul"
    settings.vlm_provider = "openai_compat"
    settings.vlm_missing_items_enabled = True
    forbidden = Mock(side_effect=AssertionError("Bulma sırasında görsel model çağrısı"))
    monkeypatch.setattr(cloud_ai, "chat_completion", forbidden)
    monkeypatch.setattr(vlm, "_chat", forbidden)
    vision = Mock(spec=["detect", "unload"])
    vision.detect.return_value = [det("bookshelf", x=300, size=200), det("bottle"), det("cup", y=350)]
    lock = Mock(side_effect=nullcontext)
    unload = Mock()
    monkeypatch.setattr(discovery, "Vision", lambda: vision)
    monkeypatch.setattr(discovery, "gpu_lock", lock)
    monkeypatch.setattr(discovery, "unload_ollama_if_loaded", unload)
    monkeypatch.setattr(discovery, "SessionLocal", lambda: nullcontext(db_session))
    queue = Mock()
    queue.prepare_data.side_effect = lambda name, **kwargs: (name, kwargs["args"])
    queue.enqueue_many.return_value = [Mock()]
    monkeypatch.setattr(jobs, "queue", lambda: queue)
    main.app.dependency_overrides[get_session] = lambda: db_session
    client = TestClient(main.app)
    try:
        yield SimpleNamespace(db=db_session, client=client, root=Path(settings.media_dir), queue=queue,
                              vision=vision, lock=lock, unload=unload)
        forbidden.assert_not_called()
    finally:
        client.close()
        main.app.dependency_overrides.clear()


def upload(api, count=1, data=None):
    return api.client.post("/room-drafts", data=data, files=[
        ("images", (f"oda{i}.jpg", jpeg(), "image/jpeg")) for i in range(count)
    ])


def ready(api, count=1, data=None):
    response = upload(api, count, data)
    assert response.status_code == 200, response.text
    draft_id = response.json()["id"]
    discovery.discover_room(draft_id)
    return "/room-drafts/" + draft_id


VIDEO_BYTES = b"\x00\x00\x00\x18ftypqt  \x00\xffoda"


def upload_video(api, name="oda.MOV"):
    return api.client.post("/room-drafts", files={"video": (name, VIDEO_BYTES, "video/quicktime")}).json()


def ready_video(api, monkeypatch):
    draft = upload_video(api)
    frames = [Image.new("RGB", (800, 600)) for _ in range(2)]
    monkeypatch.setattr(discovery, "extract_keyframes", Mock(return_value=frames))
    discovery.discover_room(draft["id"])
    return "/room-drafts/" + draft["id"]


def request_body():
    return {"room_name": "Çalışma odası", "anchors": [{"key": "shelf-1", "name": "Kitaplık", "shelf_levels": 4}],
            "items": [{"key": "bottle-1", "name": "Mavi termos"}, {"key": "cup-1", "name": "Bardak"}]}


def no_rows(api):
    for model in (Room, Anchor, Item, ItemReference, Observation):
        assert api.db.scalar(select(model)) is None


@pytest.mark.parametrize("configured,count", [(12, 10), (5, 5)])
def test_video_draft_all_frames_then_one_original_video(api, monkeypatch, configured, count):
    settings = get_settings()
    settings.video_max_frames = configured
    settings.video_max_candidates = 45
    settings.video_sample_fps = 2.5
    settings.video_min_sharpness_ratio = .7
    settings.video_min_frame_diff = .11
    monkeypatch.setattr(main, "_queue_status", lambda: dict(redis_ok=True, queue_visroom=0, queue_voice=0, workers=1))
    assert api.client.get("/status").json()["video_max_seconds"] == 18
    extract = Mock()
    monkeypatch.setattr(discovery, "extract_keyframes", extract)
    draft = upload_video(api, "blob")
    extract.assert_not_called()
    files = drafts.DraftFiles(api.root, draft["id"])
    path = "/room-drafts/" + files.id
    raw = files.file(files.load().video)
    assert raw.suffix == ".mov" and raw.read_bytes() == VIDEO_BYTES
    assert draft["video"] is True and draft["status"] == "queued" and draft["photos"] == []
    assert api.client.get(path + "/photos/0").status_code == 404
    assert raw.name not in json.dumps(draft) and "filename" not in draft
    opened = []

    def frames():
        for i in range(count):
            api.lock.assert_not_called()
            assert api.client.get(path).json()["photos"] == []
            if opened:
                with pytest.raises(ValueError):
                    opened[-1].getpixel((0, 0))
            opened.append(Image.new("RGB", (800, 600), "red" if i == count - 1 else "blue"))
            yield opened[-1]

    extract.return_value = frames()
    seen = []

    def detect(image, prompts, *, imgsz=None):
        if imgsz:
            return []
        seen.append(image.size)
        return api.vision.detect.return_value if len(seen) == count else []

    api.vision.detect.side_effect = detect
    discovery.discover_room(files.id)
    extract.assert_called_once_with(raw, stream=True, paths=None, fps=2.5, max_candidates=45, max_frames=count,
                                    min_diff=.11, min_sharpness_ratio=.7)
    api.lock.assert_called_once()
    assert seen == [(800, 600)] * count
    result = api.client.get(path)
    assert raw.name not in result.text and str(api.root) not in result.text and "filename" not in result.text
    body = result.json()
    assert body["status"] == "done" and body["video"] and len(body["photos"]) == count
    assert [s["photo_index"] for s in body["suggestions"]] == [count - 1] * 3
    assert api.client.get(body["photos"][-1]["preview_url"]).headers["content-type"] == "image/jpeg"
    assert api.client.get(body["suggestions"][1]["image_url"]).status_code == 200
    assert api.client.get(f"{path}/photos/{count}").status_code == 404
    no_rows(api)
    result = api.client.post(path + "/confirm", json=request_body())
    assert result.json()["observation_ids"] == [1]
    obs, = api.db.scalars(select(Observation))
    assert obs.source == ObservationSource.video and obs.room_id == 1 and obs.status == "queued"
    copied = Path(obs.image_path)
    assert copied.parent == api.root / "observations" and copied.suffix == ".mov"
    assert copied.read_bytes() == VIDEO_BYTES and not files.directory.exists()
    with Image.open(api.db.get(ItemReference, 1).image_path) as crop:
        assert crop.size == (124, 124) and crop.getpixel((1, 1))[0] > 250
    batch = api.queue.enqueue_many.call_args.args[0]
    assert [(name.split(".")[-1], args[0]) for name, args in batch] == [
        ("embed_references", [1, 2]), ("process_observation", 1)]
    assert [c.kwargs["timeout"] for c in api.queue.prepare_data.call_args_list] == [360, jobs.OBSERVATION_JOB_TIMEOUT]
    assert len({args[1] for _, args in batch}) == 1


def test_video_existing_room_scan_off_and_stream_cleanup(api, monkeypatch):
    api.db.add(Room(name="Salon"))
    api.db.commit()
    draft = api.client.post("/room-drafts", data={"room_id": 1},
                            files={"video": ("oda.m4v", VIDEO_BYTES, "video/x-m4v")}).json()
    folders, opened = [], []

    def run(cmd, **kwargs):
        dest = Path(cmd[-1]).parent
        folders.append(dest)
        for i, color in enumerate(("black", "white", "gray")):
            Image.new("RGB", (800, 600), color).save(dest / f"frame_{i:04d}.jpg")
        return SimpleNamespace(returncode=0)

    def open_image(path):
        if opened:
            with pytest.raises(ValueError):
                opened[-1].getpixel((0, 0))
        opened.append(Image.new("RGB", (800, 600)))
        return opened[-1]

    monkeypatch.setattr(video.subprocess, "run", run)
    monkeypatch.setattr(video, "open_image", open_image)
    discovery.discover_room(draft["id"])
    assert len(opened) == 3 and not folders[0].exists()
    response = api.client.post("/room-drafts/" + draft["id"] + "/confirm", json={
        "room_id": 1, "items": [{"key": "cup-1", "name": "Kupa"}], "scan": False,
    })
    assert response.json()["reference_ids"] == [1] and response.json()["observation_ids"] == []
    assert not (api.root / "observations").exists() and not list((api.root / "setup").iterdir())


def test_draft_photo_limits_and_video_filenames():
    photo = drafts.Photo(filename="a" * 32 + ".jpg", width=100, height=120)
    for suffix in main.ALLOWED_VIDEO_SUFFIXES:
        name = "b" * 32 + suffix
        assert drafts.Draft(video=name).photos == []
        assert len(drafts.Draft(video=name, photos=[photo] * 10, status="done").photos) == 10
    name = "b" * 32 + ".mp4"
    sentence = dict(start=0, end=1, text="a" * 300)
    assert len(drafts.Draft(video=name, use_speech=True, speech=[sentence] * 60, photos=[photo] * 34).photos) == 34
    for fields in [
        {"video": name, "use_speech": True, "photos": [photo] * 35},
        {"video": name, "use_speech": True, "speech": [sentence] * 61},
        {"video": name, "use_speech": True, "speech": [dict(sentence, text="a" * 301)]},
        {"photos": []}, {"photos": [photo] * 4}, {"video": name, "photos": [photo] * 11},
        {"video": name, "status": "done"}, {"video": "../" + name}, {"video": "b" * 32 + ".jpg"},
    ]:
        with pytest.raises(ValueError):
            drafts.Draft(**fields)


def test_speech_requires_video_and_active_notes_and_allows_preview_21(api):
    settings = get_settings()
    clip = {"video": ("oda.mp4", VIDEO_BYTES, "video/mp4")}
    data = {"use_speech": "true"}
    assert api.client.post("/room-drafts", data=data, files=clip).status_code == 422
    settings.setup_note_enabled = True
    assert upload(api, data=data).status_code == 422
    settings.vlm_provider = "ollama"
    assert api.client.post("/room-drafts", data=data, files=clip).status_code == 422
    api.queue.enqueue.assert_not_called()
    settings.vlm_provider = "openai_compat"
    body = api.client.post("/room-drafts", data=data, files=clip).json()
    assert body["use_speech"] and not body["speech"] and not body["speech_failed"]
    files = drafts.DraftFiles(api.root, body["id"])
    draft = files.load()
    name = "f" * 32 + ".jpg"
    (files.directory / name).write_bytes(jpeg())
    draft.photos = [drafts.Photo(filename=name, width=1600, height=1200)] * 22
    draft.speech = [drafts.Sentence(start=1.5, end=3, text="Masam.")]
    files.save(draft, update=True)
    path = "/room-drafts/" + files.id
    body = api.client.get(path).json()
    assert body["speech"] == [{"start": 1.5, "end": 3, "text": "Masam."}]
    assert api.client.get(path + "/photos/21").status_code == 200
    assert api.client.get(path + "/photos/22").status_code == 404
    no_rows(api)


def test_video_draft_invalid_uploads_and_queue_error(api):
    get_settings().video_max_upload_bytes = len(VIDEO_BYTES)
    clip = ("video", ("oda.mp4", VIDEO_BYTES, "video/mp4"))
    for files in [[], [clip, clip], [clip, ("images", ("oda.jpg", jpeg(), "image/jpeg"))],
                  [("video", ("x.jpg", b"x", "video/mp4"))], [("video", ("x.mp4", b"", "video/mp4"))],
                  [("video", ("blob", b"x", "audio/webm"))], [("images", clip[1])]]:
        assert api.client.post("/room-drafts", files=files).status_code == 400
    assert api.client.post("/room-drafts", files={"video": ("x.mkv", VIDEO_BYTES + b"x")}).status_code == 413
    api.queue.enqueue.assert_not_called()
    api.queue.enqueue.side_effect = RedisError("test")
    assert api.client.post("/room-drafts", files=[clip]).status_code == 503
    assert not list((api.root / "setup").iterdir())
    no_rows(api)


@pytest.mark.parametrize("failure", ["empty", "corrupt", "write", "cancel", "busy_file"])
def test_bad_video_and_cancel_during_extraction(api, monkeypatch, failure):
    draft_id = upload_video(api)["id"]
    files = drafts.DraftFiles(api.root, draft_id)
    path = "/room-drafts/" + draft_id
    raw = files.load().video
    closed = []

    def frames(*args, **kwargs):
        try:
            assert api.client.get(path).json()["status"] == "processing"
            if failure == "empty":
                return
            yield Image.new("RGB", (100, 120))
            assert len(list(files.directory.glob("*.jpg"))) == 1
            if failure == "corrupt":
                raise RuntimeError(f"Okunamadı {files.file(raw)}")
            if failure == "busy_file":
                monkeypatch.setattr(drafts.DraftFiles, "discard", Mock(side_effect=PermissionError()))
            if failure in ("cancel", "busy_file"):
                assert api.client.delete(path).status_code == 200
            if failure == "write":
                monkeypatch.setattr(Image.Image, "save", Mock(side_effect=OSError()))
            yield Image.new("RGB", (100, 120))
        finally:
            closed.append(True)

    monkeypatch.setattr(discovery, "extract_keyframes", frames)
    discovery.discover_room(draft_id)
    assert closed == [True] and not list(files.directory.glob("*.jpg"))
    if failure in ("cancel", "busy_file"):
        assert files.directory.exists() == (failure == "busy_file")
        assert api.client.get(path).status_code == 404
        assert not list(files.directory.glob("*.tmp"))
    else:
        failed = api.client.get(path).json()
        assert failed["status"] == "failed" and failed["photos"] == [] and failed["video"]
        assert "okunabilir kare" in failed["error"] and raw not in failed["error"]
        assert files.file(raw).read_bytes() == VIDEO_BYTES
    api.lock.assert_not_called()
    no_rows(api)


def test_lifecycle_local_only_original_scale_and_exif(api):
    response = upload(api, 2, {"room_name": "Çalışma odası"})
    assert response.status_code == 200, response.text
    draft = response.json()
    assert re.fullmatch("[a-f0-9]{32}", draft["id"])
    assert draft["status"] == "queued" and not draft["stalled"] and not draft["suggestions"]
    assert draft["video"] is False
    assert draft["room_name"] == "Çalışma odası"
    assert str(api.root) not in response.text and "filename" not in response.text
    photo = draft["photos"][0]
    assert (photo["width"], photo["height"]) == (1600, 1200)
    path = "/room-drafts/" + draft["id"]
    assert api.client.post(path + "/confirm", json=request_body()).status_code == 409
    api.queue.enqueue.assert_called_once_with("app.worker.discovery.discover_room", draft["id"], job_timeout=600)

    passes = []

    def inspect(image, prompts, *, imgsz=None):
        assert image.size == (800, 600)
        if imgsz is None:
            assert prompts == discovery.PROMPTS
        elif "tv" not in prompts:
            assert set(prompts) == set(discovery.ANCHORS) | {"carpet", "rug"}
        passes.append(imgsz)
        assert api.client.get(path).json()["status"] == "processing"
        return api.vision.detect.return_value

    api.vision.detect.side_effect = inspect
    discovery.discover_room(draft["id"])
    assert passes == [None, 640, 640] * 2
    api.lock.assert_called_once()
    api.unload.assert_called_once()
    api.vision.unload.assert_called_once()
    result = api.client.get(path).json()
    assert result["status"] == "done"
    assert result["suggestions"][1]["bbox"] == [200, 200, 400, 400]
    assert result["suggestions"][1]["matched_prompt"] == "bottle"
    for url, size in [(photo["preview_url"], (1280, 960)), (result["suggestions"][1]["image_url"], (248, 248))]:
        preview = api.client.get(url)
        assert preview.headers["content-type"] == "image/jpeg"
        assert preview.headers["cache-control"] == main.IMAGE_HEADERS["Cache-Control"]
        with Image.open(BytesIO(preview.content)) as image:
            assert image.size == size
    no_rows(api)
    response = api.client.post(path + "/confirm", json=request_body())
    assert response.status_code == 200, response.text
    assert response.json() == {"room_id": 1, "anchor_ids": [1], "item_ids": [1, 2],
                               "reference_ids": [1, 2], "observation_ids": [1, 2]}
    assert api.db.get(Anchor, 1).shelf_levels == 4
    anchor = api.db.get(Anchor, 1)
    assert Path(anchor.image_path).parent == api.root / "anchors"
    assert anchor.bbox == [480.0, 160.0, 800.0, 480.0]
    with Image.open(anchor.image_path) as frame_img:
        assert frame_img.size == (1280, 960) and frame_img.format == "JPEG"
    assert api.db.get(Item, 1).detector_prompt == "thermos, bottle, water bottle"
    with Image.open(api.db.get(ItemReference, 1).image_path) as image:
        assert image.size == (248, 248) and image.format == "JPEG"
    for obs in api.db.scalars(select(Observation)):
        assert obs.source == "photo" and obs.status == "queued"
        assert Path(obs.image_path).read_bytes() == jpeg()
        assert pipeline._capture_time(obs, get_settings()) == datetime(2022, 3, 4, 12, 6, 7)
    batch = api.queue.enqueue_many.call_args.args[0]
    assert [(name.split(".")[-1], args[0]) for name, args in batch] == [
        ("embed_references", [1, 2]), ("process_observation", 1), ("process_observation", 2)]
    assert [c.kwargs["timeout"] for c in api.queue.prepare_data.call_args_list] == [
        360, jobs.OBSERVATION_JOB_TIMEOUT, jobs.OBSERVATION_JOB_TIMEOUT,
    ]
    assert len({args[1] for _, args in batch}) == 1
    assert api.client.get(path).status_code == api.client.post(path + "/confirm", json=request_body()).status_code == 404
    assert not list((api.root / "setup").iterdir())


def test_setup_note_requires_active_cloud_and_is_normalized_before_limit(api):
    settings = get_settings()
    assert not settings.setup_note_enabled
    assert upload(api, data={"note": "Masam"}).status_code == 422
    settings.setup_note_enabled = True
    settings.vlm_provider = "ollama"
    assert upload(api, data={"note": "Masam"}).status_code == 422
    settings.vlm_provider = "openai_compat"
    assert upload(api, data={"note": "a" * 501}).status_code == 422
    api.queue.enqueue.assert_not_called()
    assert not (api.root / "setup").exists()
    draft = upload(api, data={"note": "  \tBenim  \n " + "ş" * 494}).json()
    assert draft["note"] == "Benim " + "ş" * 494
    assert draft["note_missing"] == [] and not draft["note_failed"]
    assert api.client.get("/room-drafts/" + draft["id"]).json()["note"] == draft["note"]
    settings.setup_note_enabled = False
    assert upload(api, data={"note": "  \t\n "}).json()["note"] is None
    no_rows(api)


def test_missed_item_from_note_becomes_reference_only_on_confirmation(api, monkeypatch):
    get_settings().setup_note_enabled = True
    chat = Mock(side_effect=[
        json.dumps([{"name": "Saatim", "phrase": "siyah saat", "look": "black watch", "type": "watch",
                     "owner": "user", "furniture": False, "track": True, "search": ["watch"]}]),
        '{"visible":true,"photo":1,"bbox_2d":[500,500,600,600],"boxes":[]}',
        '{"bbox_2d":[250,250,750,750]}',
    ])
    monkeypatch.setattr(cloud_ai, "chat_completion", chat)
    path = ready(api, data={"note": "siyah saat benim"})
    draft = api.client.get(path).json()
    watch, = [row for row in draft["suggestions"] if row["note"] == "mine"]
    assert watch["selected"] and watch["bbox"] == [792, 582, 968, 738]
    assert api.client.get(watch["image_url"]).status_code == 200
    no_rows(api)
    body = request_body() | {"items": [{"key": watch["key"], "name": "Siyah saatim"}], "scan": False}
    response = api.client.post(path + "/confirm", json=body)
    assert response.json()["reference_ids"] == [1]
    item = api.db.get(Item, 1)
    assert (item.name, item.detector_prompt) == ("Siyah saatim", "wristwatch")
    with Image.open(api.db.get(ItemReference, 1).image_path) as crop:
        assert crop.size == (218, 194)
    assert api.db.scalar(select(Observation)) is None


def test_existing_room_can_scan_without_suggestions_after_note_failure(api, monkeypatch):
    settings = get_settings()
    settings.setup_note_enabled = True
    api.db.add(Room(name="Salon"))
    api.db.commit()
    api.vision.detect.return_value = []
    monkeypatch.setattr(cloud_ai, "chat_completion", Mock(return_value="[]"))
    path = ready(api, data={"room_id": 1, "note": "Saat benim"})
    draft = api.client.get(path).json()
    assert draft["note_failed"] and draft["suggestions"] == []
    assert api.db.scalar(select(Observation)) is None
    response = api.client.post(path + "/confirm", json={"room_id": 1, "scan": True})
    assert response.json() == {"room_id": 1, "anchor_ids": [], "item_ids": [],
                               "reference_ids": [], "observation_ids": [1]}
    assert api.db.get(Observation, 1).room_id == 1


def test_existing_room_scan_off(api):
    api.db.add_all([Room(name="Salon"), Item(name="Termos", detector_prompt="thermos")])
    api.db.flush()
    api.db.add(Anchor(name="Raf", room_id=1, detector_prompt="bookshelf"))
    api.db.commit()
    path = ready(api, data={"room_id": 1})
    draft = api.client.get(path).json()
    assert draft["room_id"] == 1 and draft["room_name"] == "Salon"
    assert [s["category"] for s in draft["suggestions"]] == ["item", "item"]
    assert draft["suggestions"][0]["similar_items"] == [{"id": 1, "name": "Termos", "reference_count": 0}]
    for wrong in [request_body(), {"room_id": 2}, {"room_name": "Oda", "room_id": 1}]:
        assert api.client.post(path + "/confirm", json=wrong).status_code == 422
    response = api.client.post(path + "/confirm", json={
        "room_id": 1, "items": [{"key": "cup-1", "name": "Kupa"}], "scan": False,
    })
    assert response.json() == {"room_id": 1, "anchor_ids": [], "item_ids": [2],
                               "reference_ids": [1], "observation_ids": []}
    assert api.db.scalar(select(Observation)) is None and not (api.root / "observations").exists()
    assert len(api.queue.enqueue_many.call_args.args[0]) == 1


def test_old_draft_keeps_name_confirmation_without_guessing_item_ids(api):
    api.db.add(Item(name="Matara", detector_prompt="bottle"))
    api.db.commit()
    path = ready(api)
    files = drafts.DraftFiles(api.root, path.split("/")[-1])
    data = files.load().model_dump(mode="json")
    del data["video"], data["note"], data["note_missing"], data["note_failed"]
    del data["use_speech"], data["speech"], data["speech_failed"]
    for s in data["suggestions"]:
        del s["matched_prompt"], s["seen_photo_index"], s["note"]
        s["similar_items"] = [item["name"] for item in s["similar_items"]]
    data["suggestions"][0]["seen_count"] = 2
    files.file("draft.json").write_text(json.dumps(data), encoding="utf-8")
    old = api.client.get(path).json()
    assert old["video"] is False
    assert old["note"] is None and not old["note_missing"] and not old["note_failed"]
    assert not old["use_speech"] and not old["speech"] and not old["speech_failed"]
    suggestions = old["suggestions"]
    assert all(s["note"] is None for s in suggestions)
    assert suggestions[0]["seen_count"] == 1
    assert not suggestions[1]["similar_items"] and not suggestions[1]["selected"]
    bad = request_body() | {"items": [{"key": "bottle-1", "item_id": 1}]}
    assert api.client.post(path + "/confirm", json=bad).status_code == 422
    assert api.client.post(path + "/confirm", json=request_body()).status_code == 200


def test_identical_crops_in_one_confirmation_and_repeated_setup(api):
    api.db.add_all([Room(name="Salon"), Item(name="Matara", detector_prompt="bottle")])
    api.db.commit()
    # İki ayrı kutudaki tek renkli pikseller aynı JPEG'e dönüşür.
    api.vision.detect.return_value.append(det("thermos", .7, 550))
    body = {"room_id": 1, "items": [{"key": f"bottle-{i}", "item_id": 1} for i in (1, 2)], "scan": False}
    for expected in ([1], [], []):
        path = ready(api, data={"room_id": 1})
        response = api.client.post(path + "/confirm", json=body)
        assert response.json() == {"room_id": 1, "anchor_ids": [], "item_ids": [],
                                   "reference_ids": expected, "observation_ids": []}
        assert api.db.query(ItemReference).count() == len(list((api.root / "references").iterdir())) == 1
    api.queue.enqueue_many.assert_called_once()
    assert len(api.queue.enqueue_many.call_args.args[0]) == 1
    path = ready(api, data={"room_id": 1})
    response = api.client.post(path + "/confirm", json={**body, "scan": True})
    assert response.json()["reference_ids"] == [] and response.json()["observation_ids"] == [1]
    assert [job.split(".")[-1] for job, _ in api.queue.enqueue_many.call_args.args[0]] == ["process_observation"]


def test_multiple_references_to_one_existing_item_and_new_item_in_same_batch(api):
    api.db.add(Item(name="Matara", detector_prompt="water bottle"))
    api.db.flush()
    api.db.add(ItemReference(item_id=1, image_path="eski.jpg"))
    api.db.commit()
    # Tek renkli test fotoğrafında iki ayrı boyut, gerçekten farklı iki JPEG üretir.
    api.vision.detect.return_value.append(det("thermos", .7, 550, size=110))
    path = ready(api)
    suggestions = api.client.get(path).json()["suggestions"]
    for row in suggestions[1:3]:
        assert row["similar_items"] == [{"id": 1, "name": "Matara", "reference_count": 1}]
        assert not row["selected"]
    body = request_body()
    body["items"][0] = {"key": "bottle-1", "item_id": 1}
    body["items"].append({"key": "bottle-2", "item_id": 1})
    response = api.client.post(path + "/confirm", json=body)
    assert response.json() == {"room_id": 1, "anchor_ids": [1], "item_ids": [2],
                               "reference_ids": [2, 3, 4], "observation_ids": [1]}
    assert list(api.db.execute(select(Item.name, Item.detector_prompt).order_by(Item.id))) == [
        ("Matara", "water bottle"), ("Bardak", "cup, mug")]
    refs = list(api.db.scalars(select(ItemReference).order_by(ItemReference.id)))
    assert [ref.item_id for ref in refs] == [1, 1, 2, 1]
    assert refs[0].image_path == "eski.jpg"
    assert len({ref.image_path for ref in refs[1:] if Path(ref.image_path).is_file()}) == 3
    assert [(name.split(".")[-1], args[0]) for name, args in api.queue.enqueue_many.call_args.args[0]] == [
        ("embed_references", [2, 3, 4]), ("process_observation", 1)]
    assert [c.kwargs["timeout"] for c in api.queue.prepare_data.call_args_list] == [390, jobs.OBSERVATION_JOB_TIMEOUT]


@pytest.mark.parametrize("target", [
    {}, {"item_id": None}, {"item_id": 0}, {"item_id": True}, {"item_id": 1, "name": "Bardak"},
    {"item_id": 1, "name": None}, {"item_id": None, "name": "Matara"},
    {"item_id": 2}, {"item_id": 3}, {"item_id": 999},
])
def test_reference_target_must_be_exclusive_and_similar_in_this_draft(api, target):
    api.db.add_all([Item(name="Matara", detector_prompt="bottle"), Item(name="Kupa", detector_prompt="cup")])
    api.db.commit()
    path = ready(api)
    api.db.add(Item(name="Yeni matara", detector_prompt="bottle"))
    api.db.commit()
    body = request_body() | {"items": [{"key": "bottle-1", **target}]}
    response = api.client.post(path + "/confirm", json=body)
    assert response.status_code == 422
    if target in ({"item_id": 2}, {"item_id": 3}, {"item_id": 999}):
        assert response.json()["detail"]["field"] == "items.0.item_id"
    assert api.db.scalar(select(Room)) is None and api.db.scalar(select(ItemReference)) is None
    api.queue.enqueue_many.assert_not_called()
    assert api.client.get(path).status_code == 200


def test_deleted_reference_target_blocks_whole_confirmation_and_can_be_replaced(api):
    item = Item(name="Matara", detector_prompt="bottle")
    api.db.add(item)
    api.db.commit()
    path = ready(api)
    api.db.delete(item)
    api.db.commit()
    body = request_body()
    body["items"][0] = {"key": "bottle-1", "item_id": 1}
    response = api.client.post(path + "/confirm", json=body)
    assert response.status_code == 409 and response.json()["detail"]["field"] == "items.0.item_id"
    no_rows(api)
    api.queue.enqueue_many.assert_not_called()
    assert api.client.post(path + "/confirm", json=request_body()).status_code == 200


@pytest.mark.parametrize("failure", ["queue", "commit"])
def test_reference_rollback_preserves_existing_item_files_and_draft(api, monkeypatch, failure):
    api.db.add_all([Room(name="Salon"), Item(name="Kupa", detector_prompt="cup")])
    api.db.flush()
    path = ready(api, data={"room_id": 1})
    original = api.root / "eski.jpg"
    original.write_bytes(jpeg())
    api.db.add(ItemReference(item_id=1, image_path=str(original)))
    api.db.commit()
    before = {p: p.read_bytes() for p in api.root.rglob("*") if p.is_file()}
    body = {"room_id": 1, "items": [{"key": "cup-1", "item_id": 1}], "scan": False}
    with monkeypatch.context() as patch:
        if failure == "queue":
            patch.setattr(api.queue.enqueue_many, "side_effect", RedisError("test"))
        else:
            patch.setattr(api.db, "commit", Mock(side_effect=OperationalError("", {}, RuntimeError())))
        response = api.client.post(path + "/confirm", json=body)
        assert response.status_code == (503 if failure == "queue" else 500)
    assert api.db.get(Item, 1).name == "Kupa"
    assert list(api.db.scalars(select(ItemReference.image_path))) == [str(original)]
    assert {p: p.read_bytes() for p in api.root.rglob("*") if p.is_file()} == before
    response = api.client.post(path + "/confirm", json=body)
    assert response.json() == {"room_id": 1, "anchor_ids": [], "item_ids": [],
                               "reference_ids": [2], "observation_ids": []}


@pytest.mark.parametrize("change,field", [
    ({"anchors": []}, "anchors"), ({"room_id": 3}, "room_id"),
    ({"items": [{"name": "Yok", "key": "other"}]}, "items.0.key"),
    ({"items": [{"name": "Raf", "key": "shelf-1"}]}, "items.0.key"),
    ({"items": [{"name": "Kitaplık", "key": "cup-1"}]}, "items.0.name"),
    ({"items": [{"name": "A", "key": "cup-1"}, {"name": "B", "key": "cup-1"}]}, "items.1.key"),
    ({"items": [{"name": "İnce  Kupa", "key": "cup-1"}, {"name": "ince kupa", "key": "bottle-1"}]}, "items.1.name"),
])
def test_confirm_fields(api, change, field):
    path = ready(api)
    res = api.client.post(path + "/confirm", json=request_body() | change)
    assert res.status_code == 422 and res.json()["detail"]["field"] == field
    no_rows(api)


def test_server_owns_prompt_and_box_and_room_conflict(api):
    path = ready(api)
    for value in [{"detector_prompt": "bad"}, {"bbox": [0, 1, 2, 3]}]:
        body = request_body()
        body["items"][0].update(value)
        assert api.client.post(path + "/confirm", json=body).status_code == 422
    api.db.add(Room(name="Çalışma odası"))
    api.db.commit()
    assert api.client.post(path + "/confirm", json=request_body()).status_code == 409
    assert api.client.get(path).status_code == 200


@pytest.mark.parametrize("from_video", [False, True])
@pytest.mark.parametrize("failure", ["commit", "queue", "crop", "copy"])
def test_failure_leaves_nothing_and_allows_retry(api, monkeypatch, failure, from_video):
    path = ready_video(api, monkeypatch) if from_video else ready(api)
    before = {p: p.read_bytes() for p in api.root.rglob("*") if p.is_file()}
    with monkeypatch.context() as patch:
        if failure == "queue":
            patch.setattr(api.queue.enqueue_many, "side_effect", RedisError("test"))
        elif failure == "commit":
            patch.setattr(api.db, "commit", Mock(side_effect=OperationalError("", {}, RuntimeError())))
        elif failure == "crop":
            patch.setattr(Image.Image, "save", Mock(side_effect=OSError()))
        else:
            patch.setattr(room_setup.shutil, "copyfileobj", Mock(side_effect=OSError()))
        response = api.client.post(path + "/confirm", json=request_body())
        assert response.status_code == (503 if failure == "queue" else 500)
    if failure == "commit":
        api.queue.enqueue_many.return_value[0].cancel.assert_called_once()
    no_rows(api)
    assert {p: p.read_bytes() for p in api.root.rglob("*") if p.is_file()} == before
    assert api.client.post(path + "/confirm", json=request_body()).status_code == 200


def test_concurrent_confirm_and_cancel(api):
    path = ready(api)
    started, release = Event(), Event()

    def pause(batch):
        started.set()
        assert release.wait(10)
        return []

    api.queue.enqueue_many.side_effect = pause
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(api.client.post, path + "/confirm", json=request_body())
        try:
            assert started.wait(10)
            second = api.client.post(path + "/confirm", json=request_body() | {"room_name": "Başka oda"})
            assert second.status_code == api.client.delete(path).status_code == 409
        finally:
            release.set()
        assert first.result().status_code == 200
    assert list(api.db.scalars(select(Room.name))) == ["Çalışma odası"]


def test_postgres_barrier_precedes_enqueue_and_both_worker_reads(api, monkeypatch):
    events = []
    path = ready(api)
    barrier = jobs.setup_barrier

    def observe(session, key):
        events.append(("api", key))
        barrier(session, key)

    def enqueue(batch):
        events.append(("queue", batch[0][1][1]))
        return []

    monkeypatch.setattr(jobs, "setup_barrier", observe)
    api.queue.enqueue_many.side_effect = enqueue
    assert api.client.post(path + "/confirm", json=request_body()).status_code == 200
    key = events[0][1]
    assert events == [("api", key), ("queue", key)]
    session = Mock()
    session.get_bind.return_value.dialect.name = "postgresql"

    def execute(statement, params=None):
        if "pg_advisory_xact_lock" in str(statement):
            events.append(("wait", params["key"]))
            return []
        assert "FROM item_references" in str(statement)
        events.append(("get", ItemReference))
        return []

    session.execute.side_effect = execute
    session.get.side_effect = lambda model, _: events.append(("get", model))
    monkeypatch.setattr(pipeline, "gpu_lock", nullcontext)
    monkeypatch.setattr(pipeline, "vision", Mock())
    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(session))
    # Geri alınmış onaydan kalan işler kilidi geçtikten sonra satır bulamaz.
    pipeline.embed_references([1, 2], key)
    pipeline.embed_reference(1, key)
    pipeline.process_observation(1, key)
    assert events[2:] == [
        ("wait", key), ("get", ItemReference),
        ("wait", key), ("get", ItemReference),
        ("wait", key), ("get", Observation),
    ]


def test_anchor_added_while_reviewing_existing_room(api):
    api.db.add(Room(name="Salon"))
    api.db.commit()
    path = ready(api, data={"room_id": 1})
    api.db.add(Anchor(room_id=1, name="Yeni kitaplık", detector_prompt="shelf, bookshelf"))
    api.db.commit()
    body = request_body()
    del body["room_name"]
    body["room_id"] = 1
    assert api.client.post(path + "/confirm", json=body).status_code == 409
    assert api.db.scalar(select(Item)) is None
    body.update(anchors=[], items=[], scan=False)
    assert api.client.post(path + "/confirm", json=body).status_code == 200
    api.queue.enqueue_many.assert_not_called()


def test_upload_bounds_and_partial_cleanup(api, monkeypatch):
    assert upload(api, 4).status_code == 400
    assert upload(api, data={"room_id": 42}).status_code == 404
    for bad in [("bad.jpg", b"bozuk"), ("bad.txt", b"x"), ("big.jpg", b"x" * (main.MAX_UPLOAD_BYTES + 1))]:
        res = api.client.post("/room-drafts", files=[("images", ("a.jpg", jpeg())), ("images", bad)])
        assert res.status_code == (413 if bad[0] == "big.jpg" else 400)
        assert not list((api.root / "setup").iterdir())
    api.queue.enqueue.side_effect = RedisError("test")
    assert upload(api, 3).status_code == 503
    assert not list((api.root / "setup").iterdir())
    no_rows(api)


def test_stalled_failure_mask_cancel(api):
    draft_id = upload(api).json()["id"]
    files = drafts.DraftFiles(api.root, draft_id)
    draft = files.load()
    draft.created_at -= timedelta(minutes=31)
    files.save(draft)
    path = "/room-drafts/" + draft_id
    assert api.client.get(path).json()["stalled"]
    api.vision.detect.side_effect = OSError("Hata '/gizli/dizin/abc.jpg'")
    discovery.discover_room(draft_id)
    api.vision.unload.assert_called_once()
    failed = api.client.get(path).json()
    assert failed["status"] == "failed" and not failed["stalled"]
    assert "gizli" not in failed["error"] and "abc.jpg" in failed["error"]
    assert api.client.delete(path).status_code == 200
    discovery.discover_room(draft_id)
    assert not files.directory.exists()
    no_rows(api)


def test_cancel_during_work(api):
    draft_id = upload(api).json()["id"]

    def cancel(*args):
        assert api.client.delete("/room-drafts/" + draft_id).status_code == 200
        return []

    api.vision.detect.side_effect = cancel
    discovery.discover_room(draft_id)
    api.vision.unload.assert_called_once()
    assert not list((api.root / "setup").iterdir())


def test_guards_and_atomic_write(api, monkeypatch):
    path = ready(api)
    for identifier in ["0" * 31, "f" * 33, "g" * 32, "..%5Ctest", "a" * 30 + ".."]:
        with pytest.raises(FileNotFoundError):
            drafts.DraftFiles(api.root, identifier)
        assert api.client.get("/room-drafts/" + identifier).status_code == 404
    for suffix in ["/photos/-1", "/photos/1", "/suggestions/unknown/image"]:
        assert api.client.get(path + suffix).status_code == 404
    for method, route in [("POST", "/room-drafts"), ("POST", path + "/confirm"), ("DELETE", path)]:
        for headers in [{"Origin": "https://yabanci.example"}, {"Sec-Fetch-Site": "cross-site"}]:
            assert api.client.request(method, route, headers=headers).status_code == 403
    files = drafts.DraftFiles(api.root, path.split("/")[-1])
    with pytest.raises(FileNotFoundError):
        files.file("../draft.json")
    with monkeypatch.context() as patch:
        patch.setattr(drafts.os, "replace", Mock(side_effect=OSError()))
        with pytest.raises(OSError):
            files.save(files.load())
    assert not list(files.directory.glob("*.tmp"))
    draft = json.loads(files.file("draft.json").read_bytes())
    draft["photos"][0]["filename"] = "../secret.jpg"
    files.file("draft.json").write_text(json.dumps(draft), encoding="utf-8")
    assert api.client.get(path + "/photos/0").status_code == 404


@pytest.mark.parametrize("on_upload", [True, False])
def test_expiration_and_orphan_report(api, on_upload):
    now = datetime.now(timezone.utc)
    old, recent = [drafts.DraftFiles(api.root, upload(api).json()["id"]) for _ in range(2)]
    draft = old.load()
    draft.created_at = now - timedelta(hours=25)
    old.save(draft)
    report = cleanup_media(api.db, media_dir=api.root, now=now, dry_run=True, clean_orphans=True)
    assert report.drafts == 1 and report.orphan_files == 0 and old.directory.exists()
    if on_upload:
        assert upload(api).status_code == 200
    else:
        report = cleanup_media(api.db, media_dir=api.root, now=now, clean_orphans=True)
        assert report.drafts == 1 and report.orphan_files == 0
    assert not old.directory.exists() and recent.file("draft.json").is_file()


def test_trial_has_no_db_or_draft_and_blocks_holdout(api, tmp_path, monkeypatch):
    folder = tmp_path / "deneme"
    folder.mkdir()
    (folder / "a.jpg").write_bytes(jpeg())
    (folder / "b.jpg").write_bytes(jpeg())
    monkeypatch.setattr(discovery, "SessionLocal", Mock(side_effect=AssertionError("DB açıldı")))
    result = oda_kur_dene.scan_folder(folder, 1)
    assert result["tur_sayilari"] == {"shelf": 1, "bottle": 1, "cup": 1}
    assert json.loads((folder / "oda_kur_ozet.json").read_bytes()) == result
    assert len(list((folder / "oda_kur_gorsel").iterdir())) == 1
    assert not api.root.exists()
    (tmp_path / "_DOKUNMA.txt").touch()
    with pytest.raises(ValueError, match="dokunulmamış"):
        oda_kur_dene.scan_folder(folder)
    assert [call.kwargs for call in api.vision.detect.call_args_list] == [{}, {"imgsz": 640}, {"imgsz": 640}]


def test_furniture_pass_merges_at_original_scale_without_items_or_rugs(api):
    get_settings().max_image_side = 1600
    calls = []

    def detect(image, prompts, *, imgsz=None):
        calls.append((image.size, imgsz))
        if imgsz is None:
            return [det("chair", .65, size=200), det("bed", .32, 600), det("cup", .7, 900), det("sofa", .6, 1100)]
        if "tv" in prompts:
            return []
        assert set(prompts) == set(discovery.ANCHORS) | {"carpet", "rug"}
        assert set(prompts).isdisjoint(discovery.ITEMS)
        return [det("chair", .78, 80, 80, 160), det("bed", .56, 480, 80, 80), det("desk", .72, 320, 80, 80),
                det("rug", .99, 120), det("carpet", .99, 750), det("bottle", .99, 950)]

    api.vision.detect.side_effect = detect
    rows = api.client.get(ready(api)).json()["suggestions"]
    assert calls == [((1600, 1200), None), ((1280, 960), 640), ((1280, 960), 640)]
    assert [(s["type"], s["confidence"], s["seen_count"]) for s in rows] == [
        ("desk", .72, 1), ("chair", .78, 1), ("bed", .56, 1), ("sofa", .6, 1), ("cup", .7, 1)]
    assert rows[0]["bbox"] == [400, 100, 500, 200]


def test_tv_stand_is_suggested_from_the_tv_above_it(api):
    tv, unit = det("tv", .9, 200, 200, size=200), Detection("shelf", Box(180, 350, 480, 520), .3)
    api.vision.detect.side_effect = lambda image, prompts, *, imgsz=None: (
        [tv, unit] if imgsz == 640 else [Detection("cabinet", Box(185, 355, 480, 520), .41)]
    )
    path = "/room-drafts/" + upload(api).json()["id"]
    discovery.discover_room(path.rsplit("/", 1)[1])
    rows = api.client.get(path).json()["suggestions"]
    # Aynı mobilya ayrıca "Komodin" diye önerilmez ve kullanıcı seçmeden eklenmez.
    assert [(r["name"], r["selected"], r["detector_prompt"]) for r in rows] == [
        ("TV ünitesi", False, "tv stand, tv cabinet")]


@pytest.mark.parametrize("low, kept", [
    ([det("bed", .3, size=300)], [100, 100, 400, 400]),
    ([det("carpet", .6, size=300)], None),  # büyük karede yatak sanılan desenli halı
    ([det("bed", .9, 500, 400)], [500, 400, 600, 500]),  # halı elenir, küçük karedeki gerçek yatak kalır
    ([], None),
])
def test_bed_must_still_be_a_bed_at_low_resolution(api, low, kept):
    bed, chair = det("bed", .62, size=300), det("chair", .9, 600)
    api.vision.detect.side_effect = lambda image, prompts, *, imgsz=None: (
        [bed, chair] if imgsz is None else [d for d in low if d.prompt in prompts])
    path = "/room-drafts/" + upload(api).json()["id"]
    discovery.discover_room(path.rsplit("/", 1)[1])
    rows = {r["name"]: r["bbox"] for r in api.client.get(path).json()["suggestions"]}
    assert rows.pop("Sandalye")
    # Fotoğraf işlenmeden önce yarıya küçülür, kutular özgün ölçekte döner.
    assert rows == ({"Yatak": [2 * n for n in kept]} if kept else {})


def test_retention_cannot_erase_a_live_draft_photo(api):
    files = drafts.DraftFiles(api.root, upload(api).json()["id"])
    photo = files.file(files.load().photos[0].filename)
    obs = Observation(source="photo", status="done", image_path=str(photo),
                      created_at=datetime.now(timezone.utc) - timedelta(days=5))
    api.db.add(obs)
    api.db.commit()
    report = cleanup_media(api.db, media_dir=api.root, retention_days=1, clean_orphans=True)
    assert report.files == report.drafts == report.orphan_files == 0
    assert photo.exists() and obs.image_path == str(photo)


def test_bag_on_the_chair_hides_neither_suggestion():
    rows = select_suggestions([frame(det("backpack", .78, 540, 300, 400), det("chair", .39, 480, 300, 420))])
    assert [(s.type, s.selected) for s in rows] == [("chair", False), ("bag", True)]
    # Çeldirici mobilyayı da eşyayı da elemeye devam eder.
    assert not select_suggestions([frame(det("person", .9), det("chair", .8), det("backpack", .7))])


def test_setup_photo_ignores_the_headboard(tmp_path):
    Image.new("RGB", (1000, 1000), "white").save(tmp_path / "oda.png")
    bed = Detection("bed", Box(730, 450, 1000, 1000), .56)
    headboard = Detection("chair", Box(700, 80, 1000, 460), .78)
    vision = Mock()
    vision.detect.side_effect = lambda image, prompts, imgsz=None: [bed, headboard] if "chair" in prompts else []
    found = discovery.detect_photo(vision, tmp_path / "oda.png")
    assert {d.prompt for d in found.detections} == {"bed"}


def test_can_add_anchor_pure_rule():
    assert TWIN_KINDS == {k.type for k in ANCHOR_KINDS} - {"shelf", "tvstand"}
    for kind in ANCHOR_KINDS:
        assert can_add_anchor(kind.type, kind.detector_prompt, [], twin_anchors_active=False)
        existing = anchor_entries(((kind.detector_prompt, True),))
        assert can_add_anchor(kind.type, kind.detector_prompt, existing, twin_anchors_active=False) is False
        assert can_add_anchor(kind.type, kind.detector_prompt, existing, twin_anchors_active=True) is (
            kind.type in TWIN_KINDS
        )
    assert not can_add_anchor("bed", "bed", anchor_entries(("bed",)), twin_anchors_active=True)
    assert not can_add_anchor("bed", "bed", anchor_entries((("bed", False),)), twin_anchors_active=True)
    assert not can_add_anchor("bed", "bed", anchor_entries((("bed", True), ("bed", True))), twin_anchors_active=True)
    assert not can_add_anchor("bed", "   ", [], twin_anchors_active=True)


def test_anchor_frames_stay_unmarked_unupscaled_separate_and_decode_once(api, monkeypatch):
    get_settings().twin_anchors_enabled = False
    buf = BytesIO()
    Image.new("RGB", (600, 400), (40, 120, 200)).save(buf, "PNG")
    api.vision.detect.return_value = [
        det("desk", x=60, y=50, size=120), det("chair", x=260, y=80, size=100), det("bottle", x=420, y=90, size=60),
    ]
    res = api.client.post("/room-drafts", files=[("images", ("oda.png", buf.getvalue(), "image/png"))])
    draft_id = res.json()["id"]
    discovery.discover_room(draft_id)

    opened = []
    real_open = room_setup.open_media_image

    def spy_open(path):
        opened.append(Path(path).name)
        return real_open(path)

    monkeypatch.setattr(room_setup, "open_media_image", spy_open)
    confirm = api.client.post(f"/room-drafts/{draft_id}/confirm", json={
        "room_name": "Çalışma odası",
        "anchors": [{"key": "desk-1", "name": "Masam"}, {"key": "chair-1", "name": "Sandalyem"}],
        "items": [{"key": "bottle-1", "name": "Matara"}],
        "scan": False,
    })
    assert confirm.status_code == 200, confirm.text
    assert len(opened) == 1
    desk, chair = api.db.scalars(select(Anchor).order_by(Anchor.id)).all()
    assert desk.image_path != chair.image_path
    assert desk.bbox == [60.0, 50.0, 180.0, 170.0] and chair.bbox == [260.0, 80.0, 360.0, 180.0]
    for anchor in (desk, chair):
        path = Path(anchor.image_path)
        assert path.parent == api.root / "anchors" and path.suffix == ".jpg"
        with Image.open(path) as saved:
            assert saved.size == (600, 400) and saved.format == "JPEG"
            r, g, b = saved.getpixel((60, 50))
            assert abs(r - 40) < 10 and abs(g - 120) < 10 and abs(b - 200) < 10


def test_twin_anchor_confirmation_limits_and_name_conflict(api):
    settings = get_settings()

    def make_draft(room_id=None, suggestions=None):
        response = upload(api, data={"room_id": room_id} if room_id else None)
        draft_id = response.json()["id"]
        files = drafts.DraftFiles(api.root, draft_id)
        draft = files.load()
        draft.status = "done"
        draft.suggestions = suggestions or [
            drafts.Suggestion(key="bed-1", category="anchor", type="bed", name="Yatağım",
                              detector_prompt="bed", photo_index=0, bbox=(100, 100, 500, 400), confidence=.9, selected=True),
            drafts.Suggestion(key="note-2", category="anchor", type="bed", name="Arkadaşımın yatağı",
                              detector_prompt="bed", photo_index=0, bbox=(700, 100, 1100, 400), confidence=.8,
                              selected=True, note="other"),
        ]
        files.save(draft, update=True)
        return f"/room-drafts/{draft_id}/confirm"

    two_beds = {
        "room_name": "Yurt odası",
        "anchors": [{"key": "bed-1", "name": "Yatağım"}, {"key": "note-2", "name": "Arkadaşımın yatağı"}],
        "scan": False,
    }
    url = make_draft()
    # Ayar kapalıyken ikinci yatak 409 döner ve dosya kalmaz.
    assert api.client.post(url, json=two_beds).status_code == 409
    settings.twin_anchors_enabled = True
    settings.vlm_provider = "ollama"
    assert api.client.post(url, json=two_beds).status_code == 409
    assert not (api.root / "anchors").exists() or not list((api.root / "anchors").iterdir())

    settings.vlm_provider = "openai_compat"
    # Aynı onayda aynı ad (name_key) 409 ve alan bilgisi döndürür.
    same_name = {
        **two_beds,
        "anchors": [{"key": "bed-1", "name": "Yatağım"}, {"key": "note-2", "name": " yatağım "}],
    }
    dup = api.client.post(url, json=same_name)
    assert dup.status_code == 409 and dup.json()["detail"] == {
        "field": "anchors.1.name", "message": "Bu odada aynı adlı bir mobilya var. Farklı bir ad yaz.",
    }
    assert api.db.scalar(select(Room)) is None

    # Açıkken iki yatak farklı adlarla eklenir.
    ok = api.client.post(url, json=two_beds)
    assert ok.status_code == 200 and len(ok.json()["anchor_ids"]) == 2
    room_id = ok.json()["room_id"]
    saved_anchors = api.db.scalars(select(Anchor).where(Anchor.room_id == room_id).order_by(Anchor.id)).all()
    assert len({a.image_path for a in saved_anchors}) == 2
    assert [a.bbox for a in saved_anchors] == [[80.0, 80.0, 400.0, 320.0], [560.0, 80.0, 880.0, 320.0]]

    # Üçüncü yatak 409 döner.
    third_url = make_draft(room_id=room_id, suggestions=[
        drafts.Suggestion(key="bed-1", category="anchor", type="bed", name="Misafir yatağı",
                          detector_prompt="bed", photo_index=0, bbox=(100, 100, 300, 300), confidence=.9, selected=True),
    ])
    third = api.client.post(third_url, json={
        "room_id": room_id, "anchors": [{"key": "bed-1", "name": "Misafir yatağı"}], "scan": False,
    })
    assert third.status_code == 409 and third.json()["detail"]["field"] == "anchors"

    # Kitaplıkta ikinci mobilya açıkken de 409 döner.
    shelves_url = make_draft(suggestions=[
        drafts.Suggestion(key="shelf-1", category="anchor", type="shelf", name="Sol kitaplık",
                          detector_prompt="bookshelf, shelving unit", photo_index=0, bbox=(10, 10, 200, 400),
                          confidence=.9, selected=True),
        drafts.Suggestion(key="note-2", category="anchor", type="shelf", name="Sağ kitaplık",
                          detector_prompt="bookshelf, shelving unit", photo_index=0, bbox=(300, 10, 500, 400),
                          confidence=.8, selected=True),
    ])
    shelf_res = api.client.post(shelves_url, json={
        "room_name": "Kütüphane",
        "anchors": [{"key": "shelf-1", "name": "Sol kitaplık"}, {"key": "note-2", "name": "Sağ kitaplık"}],
        "scan": False,
    })
    assert shelf_res.status_code == 409 and shelf_res.json()["detail"]["field"] == "anchors"

    # Fotoğrafsız kayıtlı yatak bulunan odada ikinci yatak 409 döner; fotoğraf eklendikten sonra aynı ad 409,
    # farklı ad 200 döner.
    other_room = Room(name="Misafir odası")
    api.db.add(other_room)
    api.db.flush()
    legacy_bed = Anchor(room_id=other_room.id, name="Eski Yatak", detector_prompt="bed", image_path=None)
    api.db.add(legacy_bed)
    api.db.commit()

    add_url = make_draft(room_id=other_room.id, suggestions=[
        drafts.Suggestion(key="note-1", category="anchor", type="bed", name="Yeni yatak",
                          detector_prompt="bed", photo_index=0, bbox=(100, 100, 400, 300), confidence=.8, selected=True),
    ])
    no_photo = api.client.post(add_url, json={
        "room_id": other_room.id, "anchors": [{"key": "note-1", "name": "Yeni yatak"}], "scan": False,
    })
    assert no_photo.status_code == 409 and no_photo.json()["detail"]["field"] == "anchors"

    legacy_bed.image_path = saved_anchors[0].image_path
    api.db.commit()
    clash = api.client.post(add_url, json={
        "room_id": other_room.id, "anchors": [{"key": "note-1", "name": " eski  yatak "}], "scan": False,
    })
    assert clash.status_code == 409 and clash.json()["detail"] == {
        "field": "anchors.0.name", "message": "Bu odada aynı adlı bir mobilya var. Farklı bir ad yaz.",
    }
    added = api.client.post(add_url, json={
        "room_id": other_room.id, "anchors": [{"key": "note-1", "name": "Yeni yatak"}], "scan": False,
    })
    assert added.status_code == 200 and len(added.json()["anchor_ids"]) == 1


@pytest.fixture
def filmed(api, monkeypatch):
    """FFmpeg'i taklit eder. Kurulum özgün kareleri videonun yanında saklar."""
    originals = []

    def run(cmd, **kwargs):
        for i, color in enumerate(("black", "white")):
            dest = Path(cmd[-1]).with_name(f"frame_{i:04d}.jpg")
            Image.new("RGB", (800, 600), color).save(dest, quality=97)
            originals.append(dest.read_bytes())
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(video.subprocess, "run", Mock(side_effect=run))
    draft = upload_video(api)
    discovery.discover_room(draft["id"])
    files = drafts.DraftFiles(api.root, draft["id"])
    assert files.load().status == "done"
    return SimpleNamespace(files=files, originals=originals, path="/room-drafts/" + files.id,
                           body=request_body())


def test_scan_reuses_original_setup_frames_without_decoding_again(api, filmed):
    stored, = filmed.files.directory.glob("*.frames")
    assert stored.stem == Path(filmed.files.load().video).stem
    assert api.client.post(filmed.path + "/confirm", json=filmed.body).status_code == 200
    raw = Path(api.db.scalar(select(Observation.image_path)))
    kept, = (api.root / "observations").glob("*.frames")
    assert kept.stem == raw.stem and not filmed.files.directory.exists()
    with ZipFile(kept) as archive:
        assert [archive.read(n) for n in archive.namelist() if n.endswith(".jpg")] == filmed.originals
    images = pipeline._extract_frames(SimpleNamespace(image_path=str(raw)), get_settings())
    assert len(images) == 2 and video.subprocess.run.call_count == 1
    assert raw.exists() and not kept.exists()


def test_setup_frames_are_removed_on_cancel_skip_and_rollback(api, filmed):
    api.queue.enqueue_many.side_effect = api.queue.enqueue.side_effect = RedisError("kapalı")
    assert api.client.post(filmed.path + "/confirm", json=filmed.body).status_code == 503
    assert not list((api.root / "observations").iterdir()) and list(filmed.files.directory.glob("*.frames"))
    api.queue.enqueue_many.side_effect = api.queue.enqueue.side_effect = None
    assert api.client.delete(filmed.path).status_code == 200
    assert not list(api.root.rglob("*.frames"))


def test_setup_frames_are_removed_with_room_and_orphan_cleanup(api, filmed):
    assert api.client.post(filmed.path + "/confirm", json=filmed.body).status_code == 200
    kept, = (api.root / "observations").glob("*.frames")
    copy = kept.with_name("d" * 32 + ".frames")
    copy.write_bytes(kept.read_bytes())
    api.db.scalar(select(Observation)).status = "failed"
    api.db.commit()
    assert api.client.delete("/rooms/1?cascade=true").status_code == 200
    assert not kept.exists() and copy.exists()
    clean = dict(media_dir=api.root, clean_orphans=True)
    assert cleanup_media(api.db, **clean).orphan_files == 0 and copy.exists()
    later = datetime.now(timezone.utc) + timedelta(hours=2)
    assert cleanup_media(api.db, now=later, **clean).orphan_files == 1 and not copy.exists()

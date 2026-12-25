"""Kanıt karesi, referans önizlemesi ve medya sınırı. GPU ve sunucu gerektirmez."""

import os
import re
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import httpx
import pillow_heif
import pytest
from PIL import Image, ImageChops
from sqlalchemy import select
from sqlalchemy.exc import OperationalError

from app import jobs, llm, main, media, models
from app.config import get_settings
from app.db import get_session
from app.medya_temizle import cleanup_media
from app.models import Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting
from app.spatial import Box
from app.worker import pipeline
from app.worker.vision import Detection


@pytest.fixture
def root():
    directory = Path(get_settings().media_dir)
    directory.mkdir()
    return directory


@pytest.mark.parametrize("suffix", ["jpg", "png", "webp", "heic", "heif"])
def test_thumbnail_upright_rgb(root, suffix):
    path = root / f"telefon.{suffix}"
    image = Image.new("RGB", (800, 400), "red")
    image.paste("blue", (0, 200, 800, 400))
    exif = Image.Exif()
    exif[274] = 6
    if suffix in {"heic", "heif"}:
        pillow_heif.register_heif_opener()
    image.save(path, exif=exif.tobytes())
    assert media.resolve_media_path(str(path), root) == path.resolve()
    assert media.open_media_image(path).size == (400, 800)
    with Image.open(BytesIO(media.render_jpeg_thumbnail(path))) as thumb:
        assert (thumb.format, thumb.mode, thumb.size) == ("JPEG", "RGB", (240, 480))
        assert thumb.getpixel((20, 20))[2] > 220
        assert thumb.getpixel((210, 20))[0] > 220
        assert thumb.getexif().get(274, 1) == 1
    path.unlink()


@pytest.mark.parametrize("bbox", [[100, 160, 220, 230], None], ids=["tespit", "vlm_missing"])
def test_evidence_scales_boxes_and_draws_label_without_changing_input(bbox):
    image = Image.new("RGB", (800, 400), "black")
    options = dict(anchor_bbox=[40, 200, 640, 360], max_side=400)
    plain = media.render_evidence_image(image, bbox, **options)
    marked = media.render_evidence_image(image, bbox, label="Çalışma masası", **options)
    assert marked.size == (400, 200) and image.getbbox() is None
    r, g, b = marked.getpixel((20, 130))
    assert b > r and g > r
    r, g, b = marked.getpixel((50, 90))
    if bbox:
        assert g > max(r, b)
    else:
        assert (r, g, b) == (0, 0, 0)
    assert ImageChops.difference(plain, marked).getbbox() is not None


def test_partial_jpeg_removed_on_write_error(root, monkeypatch):
    def fail(self, out, *args, **kwargs):
        out.write(b"eksik")
        raise OSError("disk dolu")

    monkeypatch.setattr(Image.Image, "save", fail)
    with pytest.raises(OSError, match="disk dolu"):
        media.save_evidence_image(Image.new("RGB", (80, 40)), None, media_dir=root, obs_id=1, item_id=2)
    assert not list((root / "evidence").iterdir())


@pytest.fixture
def scene(db_session, root):
    room = Room(name="Oda")
    desk = Anchor(room=room, name="masa", detector_prompt="desk")
    thermos = Item(name="termos", detector_prompt="thermos")
    phone = Item(name="telefon", detector_prompt="phone")
    db_session.add_all([desk, thermos, phone])
    db_session.flush()
    photo = root / "oda.png"
    Image.new("RGB", (400, 240), "white").save(photo)
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path=str(photo))
    db_session.add(obs)
    db_session.commit()
    return obs, desk, thermos, phone


def _detections(thermos=0.9, phone=0.8):
    return [
        Detection("desk", Box(10, 50, 180, 105), 0.95),
        Detection("thermos", Box(40, 30, 60, 55), thermos),
        Detection("phone", Box(80, 30, 100, 55), phone),
    ]


@pytest.fixture
def worker(monkeypatch, db_session):
    settings = get_settings()
    settings.max_image_side = 200
    settings.support_prompts = []
    settings.vlm_enabled = False
    v = Mock()
    v.detect.return_value = _detections()
    v.depth_map.return_value = None
    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "gpu_lock", lambda **kwargs: nullcontext())
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", Mock())
    return v


def test_photo_evidence_uses_original_coordinates_after_vlm(worker, db_session, scene, root, monkeypatch):
    obs, _, thermos, phone = scene
    worker.detect.return_value = _detections()[:2]
    get_settings().vlm_missing_items_enabled = True
    monkeypatch.setattr(pipeline, "find_missing_items", Mock(return_value={"phone": "desk"}))
    save = Mock(wraps=media.save_evidence_image)
    monkeypatch.setattr(pipeline, "save_evidence_image", save)
    pipeline._process_photo(db_session, obs)
    rows = {s.item_id: s for s in db_session.scalars(select(Sighting))}
    assert rows[phone.id].detail["source"] == "vlm_missing"
    assert rows[phone.id].bbox is None
    assert rows[thermos.id].bbox == [80, 60, 120, 110]
    assert save.call_count == 2
    for call in save.call_args_list:
        sg = rows[call.kwargs["item_id"]]
        assert call.args[0].size == (400, 240) and call.args[1] == sg.bbox
        assert call.kwargs["anchor_bbox"] == [20, 100, 360, 210]
        assert call.kwargs["label"] == sg.item.name
        path = Path(sg.evidence_path)
        assert path.parent == root / "evidence"
        assert re.fullmatch(rf"obs{obs.id}_item{sg.item_id}_[a-f0-9]{{12}}\.jpg", path.name)
        with Image.open(path) as image:
            assert image.format == "JPEG" and image.size == (400, 240)


def test_video_evidence_uses_each_winning_frame(worker, db_session, scene, root, monkeypatch):
    obs, _, thermos, phone = scene
    obs.source = ObservationSource.video
    frames = [Image.new("RGB", (400, 240), color) for color in ("red", "blue", "yellow")]
    monkeypatch.setattr(pipeline, "extract_keyframes", Mock(return_value=frames))
    worker.detect.side_effect = [_detections(0.6, 0.97), [], _detections(0.94, 0.65), [], _detections(0.8, 0.8), []]
    pipeline._process_video(db_session, obs)
    assert [c.kwargs for c in worker.detect.call_args_list] == [{}, {"imgsz": 640}] * len(frames)
    rows = {s.item_id: s for s in db_session.scalars(select(Sighting))}
    assert len(list((root / "evidence").glob("*.jpg"))) == len(rows) == 2
    for item, frame in [(thermos, frames[1]), (phone, frames[0])]:
        assert rows[item.id].detail["video_frames"] == 3
        with Image.open(rows[item.id].evidence_path) as saved:
            assert saved.getpixel((380, 215)) == pytest.approx(frame.getpixel((380, 215)), abs=5)


def test_drawing_error_keeps_location_and_other_images(worker, db_session, scene, monkeypatch, caplog):
    obs, _, thermos, phone = scene

    def save(*args, **kwargs):
        if kwargs["item_id"] == thermos.id:
            raise ValueError("çizim hatası")
        return media.save_evidence_image(*args, **kwargs)

    monkeypatch.setattr(pipeline, "save_evidence_image", save)
    pipeline.process_observation(obs.id)
    rows = {s.item_id: s for s in db_session.scalars(select(Sighting))}
    assert obs.status == "done" and "kanıt kaydedilemedi" in caplog.text
    assert rows[thermos.id].evidence_path is None and rows[thermos.id].relation == Relation.on
    assert Path(rows[phone.id].evidence_path).is_file()


def test_interrupted_scan_and_two_jobs_leave_one_set_of_sightings(worker, db_session, scene, monkeypatch):
    obs, _, thermos, phone = scene
    created = obs.created_at
    assert obs.status_at is not None
    now = created + timedelta(minutes=1)
    monkeypatch.setattr(models, "utcnow", lambda: now)
    commit = db_session.commit

    def power_loss():
        if obs.status == "processing":
            return commit()
        assert obs.status == "done" and db_session.query(Sighting).count() == 2
        raise SystemExit

    monkeypatch.setattr(db_session, "commit", power_loss)
    with pytest.raises(SystemExit):
        pipeline.process_observation(obs.id)
    db_session.rollback()  # Kesilen bağlantının açık işlemi geri alınır.
    assert obs.status == "processing" and obs.status_at == now.replace(tzinfo=None)
    assert db_session.query(Sighting).count() == 0

    monkeypatch.setattr(db_session, "commit", commit)
    now += timedelta(minutes=21)
    assert obs.stalled
    pending = [obs.id]  # Eski iş de kuyrukta kalmış.
    monkeypatch.setattr(jobs, "enqueue_observation", pending.append)
    main.retry_observation(obs.id, db_session)
    assert pending == [obs.id, obs.id]
    now += timedelta(minutes=1)
    pipeline.process_observation(pending[0])
    assert obs.status == "done" and obs.status_at == now
    now += timedelta(minutes=1)
    pipeline.process_observation(pending[1])
    rows = db_session.scalars(select(Sighting)).all()
    assert sorted(row.item_id for row in rows) == [thermos.id, phone.id]
    assert all(row.seen_at == created.replace(tzinfo=None) for row in rows)
    assert obs.status_at < now


@pytest.mark.parametrize("video", [False, True])
def test_commit_failure_only_removes_new_evidence(worker, db_session, scene, root, monkeypatch, video):
    obs, *_ = scene
    if video:
        obs.source = ObservationSource.video
        db_session.commit()
        frames = [Image.new("RGB", (400, 240)) for _ in range(2)]
        monkeypatch.setattr(pipeline, "extract_keyframes", Mock(return_value=frames))
    folder = root / "evidence"
    folder.mkdir()
    previous = folder / "eski.jpg"
    previous.write_bytes(b"eski")
    commit = db_session.commit

    def fail_once():
        if obs.status == "processing":
            return commit()
        db_session.flush()
        assert len(list(folder.glob("*.jpg"))) == 3
        monkeypatch.setattr(db_session, "commit", commit)
        raise OperationalError("INSERT", {"evidence_path": str(folder)}, RuntimeError("kayıt hatası"))

    monkeypatch.setattr(db_session, "commit", fail_once)
    with pytest.raises(OperationalError, match="kayıt hatası"):
        pipeline.process_observation(obs.id)
    assert list(folder.iterdir()) == [previous] and Path(obs.image_path).is_file()
    assert db_session.scalar(select(Sighting)) is None
    assert obs.status == "failed" and "evidence_path" not in obs.error


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
async def client(db_session, monkeypatch):
    monkeypatch.setitem(main.app.dependency_overrides, get_session, lambda: db_session)
    monkeypatch.setattr(jobs, "enqueue_reference", Mock())
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://localhost") as api:
        yield api


def _add_sighting(db, obs, desk, item, path=None):
    sg = Sighting(item_id=item.id, observation_id=obs.id, anchor_id=desk.id, relation=Relation.on,
                  evidence_path=str(path) if path else None)
    db.add(sg)
    db.commit()
    return sg


def _outside_link(root, outside):
    link = root / "bağlantı"
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        # Windows'ta sembolik bağ yetkisi yoksa dizin bağlantısıyla aynı sınırı sına.
        import _winapi
        _winapi.CreateJunction(str(outside), str(link))
    return link


def _assert_jpeg(response, size):
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.headers["cache-control"] == "private, max-age=300"
    with Image.open(BytesIO(response.content)) as image:
        assert image.format == "JPEG" and image.size == size
        image.verify()


@pytest.mark.anyio
class TestMediaAPI:
    @pytest.mark.parametrize("case", ["parent", "symlink", "missing", "directory"])
    async def test_outside_or_missing_media_returns_404(self, case, root, scene, db_session, client):
        obs, desk, item, _ = scene
        outside = root.parent / "dışarı"
        outside.mkdir()
        Image.new("RGB", (50, 20)).save(outside / "özel.jpg")
        if case == "symlink":
            path = _outside_link(root, outside) / "özel.jpg"
            assert path.is_file()
        elif case == "parent":
            path = root / ".." / outside.name / "özel.jpg"
            assert path.is_file()
        elif case == "directory":
            path = root
        else:
            path = root / "kayıp.jpg"
        assert media.resolve_media_path(str(path), str(root)) is None
        ref = ItemReference(item_id=item.id, image_path=str(path))
        db_session.add(ref)
        sg = _add_sighting(db_session, obs, desk, item, path)
        for url in (f"/items/{item.id}/references/{ref.id}/image", f"/sightings/{sg.id}/evidence"):
            response = await client.get(url)
            assert response.status_code == 404
            assert str(path) not in response.text

    async def test_missing_records_wrong_owner_and_null_path(self, scene, db_session, client):
        obs, desk, item, other = scene
        ref = ItemReference(item_id=item.id, image_path=obs.image_path)
        db_session.add(ref)
        sg = _add_sighting(db_session, obs, desk, item)
        assert media.resolve_media_path(None, get_settings().media_dir) is None
        for url in (
            f"/items/{other.id}/references/{ref.id}/image", f"/items/999/references/{ref.id}/image",
            f"/items/{item.id}/references/999/image", "/sightings/999/evidence", f"/sightings/{sg.id}/evidence",
        ):
            assert (await client.get(url)).status_code == 404

    async def test_heic_upload_list_and_preview(self, scene, client):
        _, _, item, _ = scene
        content = BytesIO()
        pillow_heif.from_pillow(Image.new("RGB", (600, 900), "blue")).save(content)
        url = f"/items/{item.id}/references"
        response = await client.post(url, files={"image": ("referans.heic", content.getvalue(), "image/heic")})
        assert response.status_code == 200
        ref = response.json()
        assert ref["image_url"] == f"{url}/{ref['id']}/image" and not ref["has_embedding"]
        assert "image_path" not in ref
        assert (await client.get(url)).json() == [ref]
        _assert_jpeg(await client.get(ref["image_url"]), (320, 480))

    async def test_unreadable_reference_has_no_preview(self, scene, client):
        _, _, item, _ = scene
        response = await client.post(f"/items/{item.id}/references", files={"image": ("bozuk.jpg", b"bozuk")})
        assert (await client.get(response.json()["image_url"])).status_code == 404

    async def test_whereabouts_observation_and_questions(self, scene, client, db_session, root, monkeypatch, ollama_post):
        obs, desk, item, phone = scene
        path = media.save_evidence_image(
            Image.new("RGB", (1200, 600)), [10, 20, 100, 200], media_dir=root, obs_id=obs.id, item_id=item.id,
        )
        refs = [ItemReference(item_id=item.id, image_path=obs.image_path) for _ in range(2)]
        db_session.add_all(refs)
        sg = _add_sighting(db_session, obs, desk, item, path)
        manual = Observation(room_id=obs.room_id, source=ObservationSource.manual, status="done")
        db_session.add(manual)
        db_session.flush()
        other = _add_sighting(db_session, manual, desk, phone)
        url = f"/sightings/{sg.id}/evidence"
        image = await client.get(url)
        _assert_jpeg(image, (960, 480))
        assert image.content == Path(path).read_bytes()
        place = (await client.get(f"/items/{item.id}/whereabouts")).json()
        last = place["last_seen"]
        assert last["sighting_id"] == sg.id and last["evidence_url"] == url
        assert place["most_frequent"][0]["evidence_url"] is None
        row, = (await client.get(f"/observations/{obs.id}/sightings")).json()
        assert row["sighting_id"] == sg.id and row["evidence_url"] == url
        assert row["text"] == last["text"] == "masa üstünde"
        question = "Termos ve telefon nerede?"
        monkeypatch.setattr(llm, "gpu_lock", lambda **kwargs: nullcontext())
        post = ollama_post
        post.return_value.json.return_value = {"message": {"content": "İkisi de masada."}}
        monkeypatch.setattr(jobs, "run_transcription", Mock(return_value=question))
        answer = (await client.post("/ask", json={"question": question})).json()
        voice = (await client.post("/voice/ask", files={"audio": ("soru.wav", b"ses")})).json()
        assert voice == {**answer, "transcript": question} and answer["answer"] == "İkisi de masada."
        assert post.call_count == 2
        first, second = answer["evidences"]
        assert first == {
            "item_id": item.id, "item_name": item.name, "text": last["text"], "seen_at": last["seen_at"],
            "title": "Masanın üstünde",
            "sighting_id": sg.id, "evidence_url": url, "room_name": "Oda",
            "reference_urls": [f"/items/{item.id}/references/{ref.id}/image" for ref in refs],
        }
        assert second["sighting_id"] == other.id and second["evidence_url"] is None
        assert second["reference_urls"] == []
        for response in (place, row, answer, voice):
            assert "evidence_path" not in str(response) and Path(path).name not in str(response)
        for call in post.call_args_list:
            messages = str(call.kwargs["json"]["messages"])
            assert url not in messages and "/references/" not in messages and Path(path).name not in messages

        # Daha yeni sesli/elle bildirilen konuma eski fotoğraf eklenmemeli.
        latest = _add_sighting(db_session, manual, desk, item)
        post.side_effect = httpx.ConnectError("çevrimdışı")
        fallback = (await client.post("/ask", json={"question": "Termos nerede?", "use_llm": True})).json()
        assert "LLM'e ulaşılamadı" in fallback["answer"]
        card, = fallback["evidences"]
        assert card["sighting_id"] == latest.id and card["evidence_url"] is None
        assert card["reference_urls"] == first["reference_urls"]


def test_web_evidence_uses_safe_dom(web):
    dom = web("dom")
    assert dom.index("if (!imageAllowed(url))") < dom.index("img.src = url")
    for part in ('el("img")', 'img.loading = "lazy"', 'el("dialog", "viewer")', 'dialog.showModal()',
                 "row.evidence_url", "row.reference_urls", "img.onerror"):
        assert part in dom
    assert "_blank" not in dom and "window.open" not in dom
    assert "imageLink(ref.image_url" in web("item") and "previewImage(obs.preview_url" in web("scans")
    assert "result.evidences" in web("home")
    for screen in ("home", "scan", "item"):
        assert "sighting(ctx, row," in web(screen)


def test_media_cleanup_preserves_anchor_photos(db_session, root):
    now = datetime.now(timezone.utc)
    old = now - timedelta(days=40)
    for folder in ("anchors", "observations", "evidence"):
        (root / folder).mkdir(exist_ok=True)
    anchor_photo = root / "anchors" / "yatak.jpg"
    shared_evidence = root / "evidence" / "paylasilan.jpg"
    expired_photo = root / "observations" / "eski.jpg"
    orphan_evidence = root / "evidence" / "sahipsiz.jpg"
    for path in (anchor_photo, shared_evidence, expired_photo, orphan_evidence):
        path.write_bytes(b"jpeg")
        os.utime(path, (old.timestamp(), old.timestamp()))

    room = Room(name="Oda")
    db_session.add(room)
    db_session.flush()
    db_session.add_all([
        Anchor(room_id=room.id, name="Yatağım", detector_prompt="bed", image_path=str(anchor_photo)),
        Anchor(room_id=room.id, name="Masam", detector_prompt="desk", image_path=str(shared_evidence)),
        Observation(room_id=room.id, source=ObservationSource.photo, status="done",
                    image_path=str(expired_photo), created_at=old),
        Observation(room_id=room.id, source=ObservationSource.photo, status="done",
                    image_path=str(anchor_photo), created_at=old),
    ])
    db_session.commit()

    report = cleanup_media(
        db_session, media_dir=root, retention_days=7, now=now, clean_orphans=True, orphan_min_age_seconds=0,
    )
    assert report.files == 1 and report.orphan_files == 1
    assert anchor_photo.exists() and shared_evidence.exists()
    assert not expired_photo.exists() and not orphan_evidence.exists()

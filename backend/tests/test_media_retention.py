"""Ham video ve saklama süresi testleri. Yalnızca geçici dosyalar ve SQLite kullanılır."""

from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image
from pydantic import ValidationError
from sqlalchemy import select

from app import medya_temizle, whereabouts
from app.config import Settings, get_settings
from app.medya_temizle import CleanupReport, cleanup_old_media
from app.models import Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting
from app.spatial import Box
from app.worker import pipeline
from app.worker.vision import Detection

NOW = datetime(2025, 6, 1, 12, tzinfo=timezone.utc)
CUTOFF = NOW - timedelta(days=30)
OLD = CUTOFF - timedelta(days=1)


@pytest.fixture
def root():
    path = Path(get_settings().media_dir)
    path.mkdir()
    return path


def _file(path, data=b"dosya"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _observation(path, status="done", created_at=OLD):
    return Observation(source=ObservationSource.photo, image_path=str(path), status=status, created_at=created_at)


def _sighting(obs, item, path, seen_at=OLD, relation=Relation.on, anchor=None):
    return Sighting(observation_id=obs.id, item=item, anchor=anchor, relation=relation, seen_at=seen_at,
                    evidence_path=str(path) if path else None)


@pytest.fixture(params=["parent", "symlink"])
def outside_path(request, root):
    directory = root.parent / "dışarı"
    target = _file(directory / "özel.mp4")
    if request.param == "parent":
        return root / ".." / directory.name / target.name
    link = root / "bağ"
    try:
        link.symlink_to(directory, target_is_directory=True)
    except OSError as exc:
        if getattr(exc, "winerror", None) != 1314:
            raise
        # Windows'ta sembolik bağ izni yoksa dizin bağlantısı kullan.
        import _winapi
        _winapi.CreateJunction(str(directory), str(link))
    return link / target.name


def test_settings_opt_in(monkeypatch):
    monkeypatch.delenv("VIDEO_DELETE_RAW_AFTER_PROCESS", raising=False)
    monkeypatch.delenv("MEDIA_RETENTION_DAYS", raising=False)
    assert not Settings().video_delete_raw_after_process
    assert Settings().media_retention_days == 0
    with pytest.raises(ValidationError):
        Settings(media_retention_days=-1)


@pytest.fixture
def video(db_session, monkeypatch, root):
    settings = get_settings()
    settings.video_delete_raw_after_process = True
    settings.vlm_enabled = settings.vlm_missing_items_enabled = False
    settings.support_prompts = []
    room = Room(name="oda")
    db_session.add_all([Anchor(room=room, name="masa", detector_prompt="desk"),
                        Item(name="telefon", detector_prompt="phone")])
    db_session.flush()
    path = _file(root / "observations" / "oda.mp4")
    obs = Observation(room_id=room.id, source=ObservationSource.video, image_path=str(path))
    db_session.add(obs)
    db_session.commit()
    vision = Mock()
    vision.detect.return_value = [
        Detection("desk", Box(0, 50, 100, 100), 0.9),
        Detection("phone", Box(10, 30, 30, 55), 0.8),
    ]
    vision.depth_map.return_value = None
    monkeypatch.setattr(pipeline, "_vision", vision)
    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    monkeypatch.setattr(pipeline, "gpu_lock", lambda **kwargs: nullcontext())
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", Mock())
    monkeypatch.setattr(pipeline, "extract_keyframes", Mock(return_value=[Image.new("RGB", (200, 120))]))
    return obs


def _assert_done_with_evidence(session, obs):
    session.refresh(obs)
    assert obs.status == "done"
    sg = session.scalars(select(Sighting).where(Sighting.observation_id == obs.id)).one()
    with Image.open(sg.evidence_path) as image:
        assert image.format == "JPEG"
        image.verify()


@pytest.mark.parametrize("enabled", [False, True])
def test_video_cleanup_keeps_evidence(video, db_session, enabled):
    get_settings().video_delete_raw_after_process = enabled
    raw = Path(video.image_path)
    pipeline.process_observation(video.id)
    _assert_done_with_evidence(db_session, video)
    assert raw.exists() == (not enabled)
    assert video.image_path == (None if enabled else str(raw))


@pytest.mark.parametrize("failure", ["processing", "commit"])
def test_failed_video_keeps_raw(video, db_session, monkeypatch, failure):
    raw = Path(video.image_path)
    if failure == "processing":
        pipeline.extract_keyframes.side_effect = RuntimeError("kare hatası")
    else:
        commit = db_session.commit

        def fail_once():
            if video.status == "processing":
                return commit()
            db_session.flush()
            assert raw.exists() and video.status == "done"
            monkeypatch.setattr(db_session, "commit", commit)
            raise RuntimeError("kayıt hatası")

        monkeypatch.setattr(db_session, "commit", fail_once)
    with pytest.raises(RuntimeError, match="hatası"):
        pipeline.process_observation(video.id)
    db_session.refresh(video)
    assert video.status == "failed" and video.image_path == str(raw) and raw.exists()
    assert db_session.scalar(select(Sighting)) is None


@pytest.mark.parametrize("failure", ["unlink", "commit"])
def test_cleanup_failure_keeps_done_and_evidence(video, db_session, monkeypatch, caplog, failure):
    raw = Path(video.image_path)
    if failure == "unlink":
        monkeypatch.setattr(Path, "unlink", Mock(side_effect=PermissionError("dosya kilitli")))
    else:
        commit = db_session.commit

        def fail_cleanup():
            if video.image_path is None:
                raise RuntimeError("temizlik kaydedilemedi")
            commit()

        monkeypatch.setattr(db_session, "commit", fail_cleanup)
    pipeline.process_observation(video.id)
    _assert_done_with_evidence(db_session, video)
    assert "ham video temizliği" in caplog.text
    assert raw.exists() == (failure == "unlink")
    assert video.image_path == str(raw)


def test_raw_photo_is_never_auto_deleted(video, root, db_session):
    path = root / "oda.jpg"
    Image.new("RGB", (200, 120)).save(path)
    video.source, video.image_path = ObservationSource.photo, str(path)
    db_session.commit()
    pipeline.process_observation(video.id)
    _assert_done_with_evidence(db_session, video)
    assert path.exists() and video.image_path == str(path)


def test_video_outside_media_is_never_auto_deleted(video, db_session, outside_path):
    video.image_path = str(outside_path)
    db_session.commit()
    pipeline.process_observation(video.id)
    _assert_done_with_evidence(db_session, video)
    assert outside_path.exists() and video.image_path == str(outside_path)


def test_video_path_shared_with_previous_evidence(video, db_session):
    raw = Path(video.image_path)
    previous = _observation(raw.with_suffix(".png"))
    db_session.add(previous)
    db_session.flush()
    db_session.add(_sighting(previous, db_session.scalar(select(Item)), raw))
    db_session.commit()
    pipeline.process_observation(video.id)
    _assert_done_with_evidence(db_session, video)
    assert raw.exists() and video.image_path == str(raw)


@pytest.mark.parametrize("days", [0, -1])
def test_disabled_cleanup_is_noop(days, root):
    session = Mock()
    assert cleanup_old_media(session, media_dir=root, retention_days=days) == CleanupReport()
    assert not session.mock_calls


@pytest.mark.parametrize("dry_run", [True, False])
def test_retention_preserves_history_and_last_known_positions(db_session, root, dry_run):
    raw = _file(root / "oda.jpg", b"abc")
    failed = _file(root / "hata.mp4", b"xy")
    old = _file(root / "evidence" / "eski.jpg", b"1234")
    latest = _file(root / "evidence" / "son.jpg")
    second = _file(root / "evidence" / "ikinci.jpg")
    obs = _observation(raw)
    error = _observation(failed, "failed")
    db_session.add_all([obs, error])
    db_session.flush()
    phone = Item(name="telefon", detector_prompt="phone")
    cup = Item(name="kupa", detector_prompt="cup")
    desk = Anchor(room=Room(name="oda"), name="masa", detector_prompt="desk")
    expired = _sighting(obs, phone, old, anchor=desk)
    # Eşit zamanda büyük kimlik kazanır. Daha yeni belirsiz konum bu kaydı gölgelememeli.
    last = _sighting(obs, phone, latest, anchor=desk)
    other = _sighting(obs, cup, second, anchor=desk)
    db_session.add_all([expired, last, other, _sighting(obs, phone, None, NOW, None)])
    db_session.commit()
    db_session.expire_all()  # SQLite'tan saat dilimsiz yükle.
    before = whereabouts.most_frequent(db_session, phone.id)
    assert before[0].count == 2
    report = cleanup_old_media(db_session, media_dir=root, retention_days=30, now=NOW, dry_run=dry_run)
    assert report == CleanupReport(files=3, total_bytes=9, observations=2, sightings=1)
    assert not db_session.dirty
    db_session.expire_all()
    for path, stored in [(raw, obs.image_path), (failed, error.image_path), (old, expired.evidence_path)]:
        assert path.exists() == dry_run
        assert stored == (str(path) if dry_run else None)
    assert latest.exists() and whereabouts.last_seen(db_session, phone.id).evidence_path == str(latest)
    assert second.exists() and whereabouts.last_seen(db_session, cup.id).evidence_path == str(second)
    assert whereabouts.most_frequent(db_session, phone.id) == before
    assert len(db_session.scalars(select(Sighting)).all()) == 4


def test_shared_protected_paths_and_cutoff(db_session, root):
    ref = _file(root / "katalog.jpg")
    folder = _file(root / "references" / "alt" / "ref.jpg")
    queued = _file(root / "sırada.mp4")
    latest = _file(root / "son.jpg")
    boundary = _file(root / "sınır.jpg")
    recent = _file(root / "yeni.jpg")
    paths = [ref, folder, queued, latest, boundary, recent]
    observations = [_observation(path) for path in paths]
    db_session.add_all(observations)
    db_session.flush()
    item = Item(name="kalem", detector_prompt="pen")
    desk = Anchor(room=Room(name="oda"), name="masa", detector_prompt="desk")
    db_session.add_all([
        ItemReference(item=item, image_path=str(ref)),
        _observation(root / "references" / ".." / queued.name, "queued"),
        _observation(boundary, created_at=CUTOFF),
        _sighting(observations[0], item, queued, anchor=desk),
        _sighting(observations[0], item, recent, CUTOFF, None),
        _sighting(observations[0], item, latest, anchor=desk),
    ])
    db_session.commit()
    report = cleanup_old_media(db_session, media_dir=root, retention_days=30, now=NOW.replace(tzinfo=None))
    assert report == CleanupReport()
    assert all(path.exists() and obs.image_path == str(path) for path, obs in zip(paths, observations))
    assert db_session.scalar(select(ItemReference)).image_path == str(ref)


def test_shared_expired_file_counted_once_after_note_without_evidence(db_session, root):
    path = _file(root / "ortak.jpg", b"123")
    obs = _observation(path)
    db_session.add(obs)
    db_session.flush()
    item = Item(name="çanta", detector_prompt="bag")
    desk = Anchor(room=Room(name="oda"), name="masa", detector_prompt="desk")
    sg = _sighting(obs, item, path, anchor=desk)
    db_session.add_all([sg, _sighting(obs, item, None, NOW, anchor=desk)])
    db_session.commit()
    report = cleanup_old_media(db_session, media_dir=root, retention_days=30, now=NOW)
    assert report == CleanupReport(files=1, total_bytes=3, observations=1, sightings=1)
    db_session.expire_all()
    assert not path.exists() and obs.image_path is None and sg.evidence_path is None
    assert cleanup_old_media(db_session, media_dir=root, retention_days=30, now=NOW) == CleanupReport()


def test_retention_excludes_outside_media(db_session, root, outside_path):
    obs = _observation(outside_path)
    db_session.add(obs)
    db_session.flush()
    item = Item(name="anahtar", detector_prompt="key")
    desk = Anchor(room=Room(name="oda"), name="masa", detector_prompt="desk")
    sg = _sighting(obs, item, outside_path, anchor=desk)
    db_session.add_all([sg, _sighting(obs, item, None, NOW, anchor=desk)])
    db_session.commit()
    assert cleanup_old_media(db_session, media_dir=root, retention_days=30, now=NOW) == CleanupReport()
    assert outside_path.exists() and obs.image_path == sg.evidence_path == str(outside_path)


def test_retention_ignores_legacy_anchorless_sighting_when_protecting_latest(db_session, root):
    """Daha yeni ama çapasız eski bir kayıt, gerçek son konumun kanıt fotoğrafını sildirmemeli."""
    real_latest = _file(root / "evidence" / "gercek_son.jpg", b"12345")
    legacy_old = _file(root / "evidence" / "capasiz.jpg", b"99")
    obs = _observation(root / "oda.jpg")
    db_session.add(obs)
    db_session.flush()
    item = Item(name="telefon", detector_prompt="phone")
    desk = Anchor(room=Room(name="oda"), name="masa", detector_prompt="desk")
    good = _sighting(obs, item, real_latest, seen_at=OLD - timedelta(days=1), anchor=desk)
    legacy = _sighting(obs, item, legacy_old, seen_at=OLD, relation=Relation.on, anchor=None)
    db_session.add_all([good, legacy])
    db_session.commit()
    report = cleanup_old_media(db_session, media_dir=root, retention_days=30, now=NOW)
    assert report == CleanupReport(files=1, total_bytes=2, sightings=1, missing_paths=1)  # oda.jpg diskte yok
    assert real_latest.exists() and not legacy_old.exists()
    assert whereabouts.last_seen(db_session, item.id).evidence_path == str(real_latest)


def test_retention_skips_unverified_paths_and_keeps_locked_file(db_session, root, monkeypatch):
    locked = _file(root / "kilitli.mp4")
    removable = _file(root / "eski.jpg")
    skipped = [_observation(path) for path in [locked, root]]
    expired, lost = _observation(removable), _observation(root / "yok.jpg")
    db_session.add_all([*skipped, expired, lost])
    db_session.commit()
    unlink = Path.unlink

    def unlink_unlocked(path, *, missing_ok=False):
        if path == locked:
            raise PermissionError("dosya kilitli")
        unlink(path, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink_unlocked)
    report = cleanup_old_media(db_session, media_dir=root, retention_days=30, now=NOW)
    assert report == CleanupReport(files=1, total_bytes=5, observations=1, errors=1, missing_paths=1)
    db_session.expire_all()
    assert locked.exists() and all(obs.image_path for obs in skipped)
    assert not removable.exists() and expired.image_path is lost.image_path is None


def test_cli_dry_run_and_override(db_session, root, monkeypatch, capsys):
    path = _file(root / "test.jpg", b"abc")
    obs = _observation(path, created_at=datetime.now(timezone.utc) - timedelta(days=10))
    db_session.add(obs)
    db_session.commit()
    get_settings().media_retention_days = 5
    monkeypatch.setattr(medya_temizle, "SessionLocal", lambda: nullcontext(db_session))
    assert medya_temizle.main(["--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "önizleme" in output and "1 dosya (3 bayt)" in output
    assert medya_temizle.main(["--days", "20", "--dry-run"]) == 0
    assert "0 dosya" in capsys.readouterr().out
    db_session.refresh(obs)
    assert path.exists() and obs.image_path == str(path)

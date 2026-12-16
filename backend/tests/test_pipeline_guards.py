"""Görev 1.3: worker ve Redis kilidi korumaları (Y2, O8, O9). GPU/Redis/Ollama yok: sahte Vision + bellekte SQLite."""

from contextlib import contextmanager
from datetime import datetime, timezone
from unittest import mock

import pytest
from PIL import Image

from app import gpulock
from app.gpulock import gpu_lock
from app.models import Anchor, Item, Observation, ObservationSource, Relation, Room, Sighting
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

    def detect(image, prompts):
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

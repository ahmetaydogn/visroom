"""A1 okuma uçları ve gözlem durumları. Veritabanı bellekte, işleyici ve kuyruk taklit edilir."""

import runpy
import warnings
from contextlib import nullcontext
from datetime import datetime, timedelta
from io import BytesIO
from pathlib import Path
from unittest.mock import Mock

import pytest
from PIL import Image
from redis.exceptions import RedisError
from sqlalchemy import event
from sqlalchemy.exc import OperationalError

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from app import main, models, whereabouts
from app.config import get_settings
from app.db import get_session
from app.models import (
    EMBED_DIM, Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting, Stack,
    StackMember,
)
from app.schemas import PlaceOut
from app.worker import pipeline

NOW = datetime(2026, 12, 1, 12)


@pytest.fixture
def client(db_session, monkeypatch):
    monkeypatch.setitem(main.app.dependency_overrides, get_session, lambda: db_session)
    return TestClient(main.app)  # uygulama açılışındaki göçleri çalıştırma


@pytest.fixture
def catalog(db_session, tmp_path):
    """Çapa ile gözlemin odaları farklı. Eşit zamandaki iki kaydı iki daha yeni belirsiz kayıt izliyor."""
    db_session.add_all([Room(id=9, name="salon"), Room(id=2, name="mutfak"),
                        Item(id=8, name="telefon", detector_prompt="phone"),
                        Item(id=3, name="termos", detector_prompt="thermos", aliases=["matara"])])
    db_session.flush()
    db_session.add_all([
        Anchor(id=6, room_id=9, name="kitaplık", detector_prompt="bookshelf"),
        Anchor(id=4, room_id=9, name="masa", detector_prompt="desk"),
        Observation(id=1, room_id=9, source=ObservationSource.manual, status="done", created_at=NOW),
        Observation(id=2, room_id=2, source=ObservationSource.photo, status="done", created_at=NOW,
                    image_path=str(tmp_path / "özel-foto.png")),
        Observation(id=3, room_id=2, source=ObservationSource.video, status="processing", created_at=NOW,
                    image_path=str(tmp_path / "özel-video.mp4")),
        Observation(id=4, room_id=None, source=ObservationSource.voice, status="done", created_at=NOW),
        Observation(id=5, room_id=9, source=ObservationSource.photo, status="queued", created_at=NOW),
    ])
    db_session.flush()
    later = NOW + timedelta(minutes=1)
    db_session.add_all([
        Sighting(id=10, item_id=3, observation_id=1, anchor_id=4, relation=Relation.on, seen_at=NOW),
        Sighting(id=11, item_id=3, observation_id=2, anchor_id=6, relation=Relation.inside, seen_at=NOW,
                 detail={"shelf_level": 2}, confidence=0.875, bbox=[1.4, 2.7, 20, 30],
                 evidence_path=str(tmp_path / "özel-kanıt.jpg")),
        Sighting(id=12, item_id=3, observation_id=2, anchor_id=4, seen_at=later),
        Sighting(id=13, item_id=3, observation_id=2, relation=Relation.on, seen_at=later),
        Sighting(id=14, item_id=8, observation_id=2, seen_at=later),
        Sighting(id=15, item_id=3, observation_id=1, anchor_id=4, relation=Relation.on,
                 seen_at=NOW - timedelta(minutes=1)),
        ItemReference(id=17, item_id=3, image_path=str(tmp_path / "özel-ref.jpg"), embedding=[0.1] * EMBED_DIM),
        ItemReference(id=7, item_id=3, image_path=str(tmp_path / "özel-ilk.jpg")),
    ])
    db_session.commit()


def test_overview_matches_last_seen_and_counts_only_known_locations(catalog, client, db_session):
    rows = client.get("/items/overview").json()
    assert [r["item"] for r in rows] == client.get("/items").json()
    assert [r["item"]["id"] for r in rows] == [3, 8]
    for row in rows:
        item_id = row["item"]["id"]
        last = whereabouts.last_seen(db_session, item_id)
        assert row["last_seen"] == (PlaceOut.model_validate(last).model_dump(mode="json") if last else None)
        assert row["last_seen"] == client.get(f"/items/{item_id}/whereabouts").json()["last_seen"]
    first, other = rows
    assert first["sighting_count"] == 3 and first["last_seen"]["sighting_id"] == 11
    assert first["reference_count"] == 2 and first["pending_reference_count"] == 1
    assert first["reference_url"] == "/items/3/references/7/image"
    assert other["last_seen"] is None and other["reference_url"] is None
    assert other["sighting_count"] == other["reference_count"] == other["pending_reference_count"] == 0
    assert [r["id"] for r in client.get("/rooms").json()] == [2, 9]
    assert [a["id"] for a in client.get("/rooms/9/anchors").json()] == [4, 6]


def test_facts_use_anchor_room_even_when_observation_room_differs(catalog, client):
    data = client.get("/items/3/whereabouts").json()
    last = data["last_seen"]
    assert (last["room_id"], last["room_name"], last["anchor_name"], last["relation"], last["source"]) == (
        9, "salon", "kitaplık", "inside", "photo",
    )
    assert [(p["room_id"], p["room_name"], p["anchor_name"], p["relation"], p["source"], p["count"])
            for p in data["most_frequent"]] == [
        (9, "salon", "masa", "on", None, 2), (9, "salon", "kitaplık", "inside", None, 1),
    ]
    answer = client.post("/ask", json={"question": "Termos nerede?"}).json()
    assert answer["evidences"][0]["room_name"] == "salon"
    assert answer["evidences"][0]["text"] == last["text"] == "kitaplık, alttan 2. raf"
    assert answer["evidences"][0]["title"] == last["title"] == "Kitaplıkta alttan 2. raf"
    assert last["shelf_level"] == 2
    assert [(p["title"], p["shelf_level"]) for p in data["most_frequent"]] == [
        ("Masanın üstünde", None), ("Kitaplıkta alttan 2. raf", 2),
    ]
    assert "salonda görüldü: kitaplık, alttan 2. raf" in answer["facts"] and "mutfak" not in answer["facts"]
    assert answer["facts"].endswith(
        "En sık görüldüğü yerler: salonda masa üstünde (2 kez); salonda kitaplık, alttan 2. raf (1 kez)"
    )


def test_item_history_and_pagination(catalog, client):
    url = "/items/3/sightings"
    rows = client.get(url).json()
    assert [r["sighting_id"] for r in rows] == [11, 10, 15]
    assert rows[0] == {
        "sighting_id": 11, "observation_id": 2, "seen_at": NOW.isoformat(), "text": "kitaplık, alttan 2. raf",
        "title": "Kitaplıkta alttan 2. raf",
        "relation": "inside", "anchor_id": 6, "anchor_name": "kitaplık", "room_id": 9, "room_name": "salon",
        "detail": {"shelf_level": 2}, "confidence": 0.875, "source": "photo", "evidence_url": "/sightings/11/evidence",
    }
    assert rows[1]["source"] == "manual" and rows[1]["evidence_url"] is None
    assert client.get(f"{url}?limit=1&offset=1").json() == rows[1:2]
    assert client.get(f"{url}?limit=200&offset=3").json() == []
    assert client.get("/items/8/sightings").json() == []


def test_history_default_limit_and_overview_partition_per_item(catalog, client, db_session):
    db_session.add_all([
        Sighting(item_id=8, observation_id=4, anchor_id=4, relation=Relation.under, seen_at=NOW)
        for _ in range(21)
    ])
    db_session.commit()
    url = "/items/8/sightings"
    rows = client.get(url).json()
    assert len(rows) == 20 and len(client.get(f"{url}?offset=20").json()) == 1
    first, second = client.get("/items/overview").json()
    assert first["sighting_count"] == 3 and first["last_seen"]["sighting_id"] == 11
    assert second["sighting_count"] == 21 and second["last_seen"]["source"] == "voice"
    assert second["last_seen"]["sighting_id"] == rows[0]["sighting_id"]


@pytest.mark.parametrize("path", ["/items/3/sightings", "/observations"])
@pytest.mark.parametrize("params", ["limit=0", "limit=201", "offset=-1"])
def test_pagination_bounds(client, path, params):
    assert client.get(f"{path}?{params}").status_code == 422


@pytest.mark.parametrize("path", ["/items/99/sightings", "/observations/99/sightings", "/observations/99/image"])
def test_missing_record_is_404(client, path):
    assert client.get(path).status_code == 404


def test_observations_filters_and_preview_urls(catalog, client):
    rows = client.get("/observations").json()
    assert [o["id"] for o in rows] == [5, 4, 3, 2, 1]
    assert [o["source"] for o in rows] == ["photo", "voice", "video", "photo", "manual"]
    assert [o["sighting_count"] for o in rows] == [0, 0, 0, 1, 2]
    assert [o["preview_url"] for o in rows] == [None, None, None, "/observations/2/image", None]
    assert rows[1]["room_name"] is None and rows[3]["room_name"] == "mutfak"
    assert client.get("/observations/3").json()["source"] == "video"
    assert client.get("/observations?scans_only=true").json() == [rows[0], rows[2], rows[3]]
    assert client.get("/observations?room_id=9").json() == [rows[0], rows[4]]
    assert client.get("/observations?room_id=2&scans_only=true&limit=1&offset=1").json() == [rows[3]]
    assert client.get("/observations?room_id=99").json() == []


def test_video_preview_uses_best_located_evidence_from_same_observation(catalog, client, db_session):
    db_session.add(Observation(id=6, room_id=2, source=ObservationSource.video, status="done", created_at=NOW))
    db_session.flush()
    for key, obs, confidence, anchor, relation, path in [
        (20, 3, .45, 4, Relation.on, "a.jpg"),
        (21, 3, .85, 4, Relation.on, "b.jpg"),
        (22, 3, .85, 4, Relation.on, "c.jpg"),
        (23, 3, .90, 4, None, "d.jpg"),
        (24, 3, .95, None, Relation.near, "e.jpg"),
        (25, 3, .99, 4, Relation.on, None),
        (26, 6, 1, 4, Relation.on, ""),
    ]:
        db_session.add(Sighting(id=key, item_id=3, observation_id=obs, confidence=confidence,
                                anchor_id=anchor, relation=relation, evidence_path=path))
    db_session.commit()
    rows = client.get("/observations?scans_only=true&room_id=2").json()
    assert [(r["id"], r["sighting_count"], r["preview_url"]) for r in rows] == [
        (6, 1, None), (3, 4, "/sightings/21/evidence"), (2, 1, "/observations/2/image"),
    ]


def test_observation_sightings_keep_uncertain_detections(catalog, client):
    assert client.get("/observations/5/sightings").json() == []
    rows = client.get("/observations/2/sightings").json()
    assert [r["sighting_id"] for r in rows] == [11, 12, 13, 14]
    assert rows[0] == {
        "sighting_id": 11, "item_id": 3, "item": "termos", "anchor_id": 6, "anchor": "kitaplık",
        "seen_at": NOW.isoformat(), "relation": "inside", "detail": {"shelf_level": 2},
        "text": "kitaplık, alttan 2. raf", "confidence": 0.875, "bbox": [1, 3, 20, 30],
        "title": "Kitaplıkta alttan 2. raf",
        "evidence_url": "/sightings/11/evidence",
    }
    assert rows[-1]["anchor_id"] is None and rows[-1]["text"] == "konumu belirsiz"
    assert rows[-1]["title"] == "Konumu belirsiz"


def test_preview_is_private_jpeg_for_photos_only(catalog, client, db_session):
    photo = Path(get_settings().media_dir) / "foto.png"
    photo.parent.mkdir()
    Image.new("RGB", (720, 1440)).save(photo)
    for obs_id in (1, 2, 3, 4):
        db_session.get(Observation, obs_id).image_path = str(photo)
    db_session.commit()
    response = client.get("/observations/2/image")
    assert response.status_code == 200 and response.headers["content-type"] == "image/jpeg"
    assert response.headers["Cross-Origin-Resource-Policy"] == "same-origin"
    assert response.headers["cache-control"] == "private, max-age=300"
    with Image.open(BytesIO(response.content)) as image:
        assert image.format == "JPEG" and image.size == (480, 960)
    for obs_id in (1, 3, 4, 5):
        assert client.get(f"/observations/{obs_id}/image").status_code == 404
    photo.write_bytes(b"bozuk")
    response = client.get("/observations/2/image")
    assert response.status_code == 404 and response.json() == {"detail": "gözlem fotoğrafı okunamadı"}


def test_external_media_is_not_served_or_exposed(catalog, client, db_session, tmp_path):
    Path(get_settings().media_dir).mkdir()
    obs = db_session.get(Observation, 2)
    Image.new("RGB", (100, 100)).save(obs.image_path)
    obs.error = f"Okunamadı: '{obs.image_path}'"
    db_session.commit()
    assert client.get("/observations/2/image").status_code == 404
    for url in (
        "/items/overview", "/items/3/sightings", "/items/3/whereabouts", "/observations",
        "/observations/2", "/observations/2/sightings", "/observations/2/image",
    ):
        response = client.get(url)
        assert response.status_code == (404 if url.endswith("/image") else 200)
        assert tmp_path.name not in response.text
        assert "image_path" not in response.text and "evidence_path" not in response.text
        assert "özel-kanıt" not in response.text and "özel-ilk" not in response.text


def test_stacks_sorted_with_members_and_empty_stack(catalog, db_session, client):
    db_session.add_all([Stack(id=6, name="Boş"), Stack(id=2, name="Kitaplar")])
    db_session.flush()
    db_session.add_all([StackMember(stack_id=2, item_id=3, position=2), StackMember(stack_id=2, item_id=8, position=1)])
    db_session.commit()
    assert client.get("/stacks").json() == [
        {"id": 2, "name": "Kitaplar", "members": [
            {"item_id": 8, "item_name": "telefon", "position": 1},
            {"item_id": 3, "item_name": "termos", "position": 2},
        ]},
        {"id": 6, "name": "Boş", "members": []},
    ]


def test_list_query_counts_do_not_grow_and_vectors_stay_in_db(client, db_session):
    def measure(url, size):
        db_session.expire_all()
        columns = []

        def record(conn, cursor, *args):
            columns.append([col[0] for col in cursor.description])

        engine = db_session.get_bind()
        event.listen(engine, "after_cursor_execute", record)
        try:
            response = client.get(url)
        finally:
            event.remove(engine, "after_cursor_execute", record)
        assert response.status_code == 200 and len(response.json()) == size
        assert not any("embedding" in name for names in columns for name in names)
        return len(columns)

    def counts(size):
        return [measure(url, size) for url in ("/items/overview", "/observations", "/stacks")]

    for i in range(1, 13):
        item = Item(name=f"kitap {i}", detector_prompt="book")
        desk = Anchor(name="masa", room=Room(name=f"oda {i}"), detector_prompt="desk")
        stack = Stack(name=f"yığın {i}", members=[StackMember(position=1, item=item)])
        db_session.add_all([stack, desk])
        db_session.flush()
        obs = Observation(room_id=desk.room_id, source=ObservationSource.video if i % 2 else ObservationSource.photo)
        db_session.add(obs)
        db_session.flush()
        db_session.add_all([
            Sighting(item=item, observation_id=obs.id, anchor=desk, relation=Relation.on, evidence_path="kare.jpg"),
            ItemReference(item=item, image_path="kitap.jpg"),
        ])
        db_session.commit()
        if i == 1:
            single = counts(1)
    assert counts(12) == single == [2, 1, 1]


def test_status_counts_active_states_separately(catalog, client, monkeypatch):
    monkeypatch.setattr(main, "_queue_status", lambda: {
        "redis_ok": False, "queue_visroom": None, "queue_voice": None, "workers": None,
    })
    get_settings().video_max_upload_bytes = 123456
    status = client.get("/status").json()
    assert status["queued_observations"] == status["processing_observations"] == 1
    assert status["max_upload_bytes"] == main.MAX_UPLOAD_BYTES and status["video_max_upload_bytes"] == 123456


@pytest.fixture
def scan_file(monkeypatch):
    path = Path(get_settings().media_dir) / "oda.jpg"
    path.parent.mkdir()
    path.write_bytes(b"oda")
    monkeypatch.setattr(main.jobs, "enqueue_observation", Mock())
    return str(path)


@pytest.mark.parametrize("source", ["photo", "video"])
@pytest.mark.parametrize("status", ["failed", "processing", "queued"])
def test_retry_preserves_original_and_commits_before_queue(client, db_session, scan_file, source, status):
    old = models.utcnow() - timedelta(days=1)
    error = "İş kuyruğuna ulaşılamadı, dosya işlenmedi. Yeniden yükleyin." if status == "failed" else None
    obs = Observation(source=source, image_path=scan_file, status=status, created_at=old, status_at=old, error=error)
    db_session.add(obs)
    db_session.commit()
    path = f"/observations/{obs.id}"
    before = client.get(path).json()
    assert before["retryable"] and client.get("/observations").json()[0]["retryable"]
    assert "Yeniden yükleyin" not in (before["error"] or "")

    # SQLite kilit almaz. ORM'nin kilitli sorgu ürettiğini lehçeden bağımsız olarak denetle.
    statements = []

    @event.listens_for(db_session, "do_orm_execute")
    def record_query(state):
        statements.append(str(state.statement))

    def enqueue(key):
        assert not db_session.in_transaction()
        assert key == obs.id and obs.status == "queued" and obs.error is None

    main.jobs.enqueue_observation.side_effect = enqueue
    start = models.utcnow()
    result = client.post(path + "/retry")
    assert result.status_code == 200
    assert "FOR UPDATE" in statements[0]
    assert result.json() == {**before, "status": "queued", "error": None, "stalled": False, "retryable": False}
    assert start <= obs.status_at <= models.utcnow()
    assert obs.image_path == scan_file and Path(scan_file).read_bytes() == b"oda"
    again = client.post(path + "/retry")
    assert again.status_code == 409 and again.json()["detail"]["code"] == "not_retryable"
    main.jobs.enqueue_observation.assert_called_once_with(obs.id)


@pytest.mark.parametrize("source,status", [
    ("manual", "failed"), ("voice", "failed"), ("photo", "done"), ("video", "processing"), ("photo", "queued"),
])
def test_retry_rejects_other_sources_and_states(client, db_session, scan_file, source, status):
    obs = Observation(source=source, status=status, image_path=scan_file)
    db_session.add(obs)
    db_session.commit()
    assert obs.status_at is not None
    assert not client.get("/observations/1").json()["retryable"]
    response = client.post("/observations/1/retry")
    assert response.status_code == 409 and response.json()["detail"]["code"] == "not_retryable"
    assert client.post("/observations/2/retry").status_code == 404
    main.jobs.enqueue_observation.assert_not_called()


@pytest.mark.parametrize("kind", ["empty", "missing", "outside"])
def test_retry_checks_file_only_on_post(client, db_session, scan_file, tmp_path, kind):
    outside = tmp_path / "oda.jpg"
    outside.write_bytes(b"oda")
    path = {"empty": None, "missing": scan_file + ".yok", "outside": str(outside)}[kind]
    obs = Observation(source="photo", status="failed", image_path=path, error="hata")
    db_session.add(obs)
    db_session.commit()
    for row in (client.get("/observations").json()[0], client.get("/observations/1").json()):
        assert row["retryable"] is bool(path) and "image_path" not in row
    response = client.post("/observations/1/retry")
    assert response.status_code == 409 and response.json()["detail"]["code"] == "file_missing"
    assert (obs.status, obs.error) == ("failed", "hata")
    main.jobs.enqueue_observation.assert_not_called()


def test_retry_redis_failure_keeps_file_and_allows_retry(client, db_session, scan_file):
    obs = Observation(source="video", image_path=scan_file, status="failed")
    db_session.add(obs)
    db_session.commit()
    main.jobs.enqueue_observation.side_effect = RedisError("gizli")
    start = models.utcnow()
    assert client.post("/observations/1/retry").status_code == 503
    assert obs.status == "failed" and obs.status_at >= start and obs.retryable
    assert "yeniden dene" in obs.error and "gizli" not in obs.error and Path(scan_file).is_file()


@pytest.fixture
def worker(db_session, monkeypatch):
    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    monkeypatch.setattr(pipeline, "_vision", Mock())
    monkeypatch.setattr(pipeline, "gpu_lock", Mock(return_value=nullcontext()))
    monkeypatch.setattr(pipeline, "_extract_frames", Mock(return_value=[]))
    monkeypatch.setattr(pipeline, "_capture_time", Mock(return_value=NOW))
    monkeypatch.setattr(pipeline, "_process_video", Mock())
    monkeypatch.setattr(pipeline, "_process_photo", Mock())


@pytest.mark.parametrize("source", [ObservationSource.photo, ObservationSource.video])
@pytest.mark.parametrize("initial", ["queued", "processing"])
def test_processing_is_committed_before_heavy_work_and_retries(worker, db_session, source, initial):
    obs = Observation(source=source, status=initial)
    db_session.add(obs)
    db_session.commit()
    committed = []

    @event.listens_for(db_session, "after_commit")
    def record_commit(session):
        committed.append(obs.status)

    def check_frames(*args):
        assert committed == ["processing"]
        return []

    def check_lock(**kwargs):
        assert committed == ["processing"]
        return nullcontext()

    pipeline._extract_frames.side_effect = check_frames
    pipeline.gpu_lock.side_effect = check_lock
    pipeline.process_observation(obs.id)
    assert committed == ["processing", "done"] and obs.error is None
    pipeline.gpu_lock.assert_called_once()
    if source == ObservationSource.video:
        pipeline._extract_frames.assert_called_once()
        pipeline._process_video.assert_called_once()
    else:
        pipeline._process_photo.assert_called_once()
    pipeline.process_observation(obs.id)
    assert committed == ["processing", "done"]
    pipeline.gpu_lock.assert_called_once()


def test_processing_commit_failure_rolls_back_and_marks_failed(worker, db_session, monkeypatch):
    obs = Observation(source=ObservationSource.video)
    db_session.add(obs)
    db_session.commit()
    now = models.utcnow() + timedelta(minutes=1)
    monkeypatch.setattr(models, "utcnow", lambda: now)
    commit = db_session.commit

    def fail_first_commit():
        assert obs.status == "processing"
        db_session.flush()
        monkeypatch.setattr(db_session, "commit", commit)
        raise OperationalError("UPDATE", {"image_path": "gizli.jpg"}, RuntimeError("durum yazılamadı"))

    monkeypatch.setattr(db_session, "commit", fail_first_commit)
    with pytest.raises(OperationalError, match="durum yazılamadı"):
        pipeline.process_observation(obs.id)
    db_session.rollback()
    db_session.refresh(obs)
    assert obs.status == "failed" and obs.error == "Gözlem kaydedilemedi."
    assert obs.status_at == now.replace(tzinfo=None)
    pipeline._extract_frames.assert_not_called()
    pipeline.gpu_lock.assert_not_called()


def test_demo_waits_while_processing(monkeypatch):
    demo = runpy.run_path(str(main.WEB_DIR.parent / "scripts" / "deneme.py"))
    monkeypatch.setattr(demo["time"], "sleep", Mock())
    client = Mock()
    responses = [Mock(), Mock()]
    for response, status in zip(responses, ("processing", "done")):
        response.json.return_value = {"id": 7, "status": status}
    client.get.side_effect = responses
    assert demo["wait_for"](client, {"id": 7, "status": "queued"})["status"] == "done"
    assert client.get.call_count == 2

"""Görev 7.2: GPU kilidi ve zaman aşımı, VLM süre bütçesi, yerel güvenlik, kuyruk/oturum sağlamlığı, medya temizliği ve
docker-compose yapısı. GPU, Redis, Ollama, PostgreSQL ve Docker gerektirmez (göç testleri: test_migrations.py)."""

import ast
import os
import threading
import warnings
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pillow_heif
import pytest
import yaml
from PIL import Image
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import LockNotOwnedError
from redis.lock import Lock
from rq.exceptions import InvalidJobOperation, NoSuchJobError
from sqlalchemy import create_engine, event, select
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

with warnings.catch_warnings():
    # Starlette, TestClient için httpx yerine httpx2 öneriyor. Yalnızca bu uyarı.
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from app import cloud_ai, db, gpulock, jobs, llm, main, media, medya_temizle
from app.config import Settings, get_settings
from app.db import Base, get_session
from app.gpulock import GpuBusyError, gpu_lock, unload_ollama_if_loaded
from app.medya_temizle import CleanupReport, cleanup_media
from app.models import Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting
from app.spatial import Box
from app.worker import pipeline, vlm
from app.worker.vision import Detection, JobTimeoutException

REPO = Path(__file__).resolve().parents[2]
OLLAMA = "http://localhost:11434"


# --------------------------------------------------------------------------- GPU kilidi

def _lock_client(lock):
    return Mock(lock=Mock(return_value=lock))


@pytest.mark.parametrize("options, wait", [
    ({"wait_timeout": 10.0}, 10.0), ({"blocking_timeout": 7}, 7), ({"blocking_timeout": 7, "wait_timeout": 0}, 0), ({}, 180),
])
def test_required_lock_raises_when_gpu_is_busy(monkeypatch, options, wait):
    lock = Mock(acquire=Mock(return_value=False))
    client = _lock_client(lock)
    monkeypatch.setattr(gpulock.Redis, "from_url", Mock(return_value=client))
    with pytest.raises(GpuBusyError):
        with gpu_lock(required=True, **options):
            pytest.fail("GPU doluyken gövde çalışmamalı")
    assert client.lock.call_args.kwargs["blocking_timeout"] == wait
    lock.release.assert_not_called()
    lock.extend.assert_not_called()
    client.close.assert_called_once_with()


@pytest.mark.parametrize("required", [False, True])
def test_unreachable_redis_continues_without_lock(monkeypatch, caplog, required):
    client = _lock_client(Mock(acquire=Mock(side_effect=RedisConnectionError("Redis yok"))))
    monkeypatch.setattr(gpulock.Redis, "from_url", Mock(return_value=client))
    ran = []
    with gpu_lock(required=required):
        ran.append(True)
    assert ran == [True] and "kilitsiz devam" in caplog.text
    client.close.assert_called_once_with()


class FakeRedis:
    """redis-py'nin gerçek Lock sınıfının kullandığı kadarıyla bellek içi Redis."""

    def __init__(self):
        self.token, self.events, self.extended = None, [], threading.Event()

        class IsolatedLock(Lock):  # betikler sınıfta önbelleğe alınır, gerçek Lock kirlenmesin
            lua_release = lua_extend = lua_reacquire = None

        self.lock = lambda name, **kwargs: IsolatedLock(self, name, **kwargs)

    def set(self, name, token, nx, px):
        assert nx and self.token is None
        self.token = token
        self.events.append(("al", px))
        return True

    def register_script(self, script):
        def run(keys, args, client):
            if self.token is None or args[0] != self.token:
                return 0
            if script == Lock.LUA_EXTEND_SCRIPT:
                self.events.append(("uzat", args[1], args[2]))
                self.extended.set()
            elif script == Lock.LUA_RELEASE_SCRIPT:
                self.events.append(("bırak",))
                self.token = None
            return 1

        return Mock(side_effect=run)  # düz işlev sınıfa atanınca yönteme dönüşürdü


def _renewal_threads():
    return [t for t in threading.enumerate() if t.name == "gpu-kilidi-yenileme"]


@pytest.mark.parametrize("fails", [False, True])
def test_long_job_renews_lock_from_background_thread(caplog, fails):
    """Gerçek redis-py kilidiyle: yenileme başka bir iş parçacığından da jetonu görmeli."""
    redis = FakeRedis()
    with pytest.raises(ValueError) if fails else nullcontext():
        with gpu_lock(timeout=60, client=redis, renew_interval=0.01):
            thread, = _renewal_threads()
            assert thread.daemon
            assert redis.extended.wait(5)
            if fails:
                raise ValueError("iş düştü")
    # İş parçacığı kilit bırakılmadan önce durdu: bırakma son olaydır.
    assert redis.events[0] == ("al", 60_000) and redis.events[1] == ("uzat", 60_000, "1")
    assert redis.events[-1] == ("bırak",) and redis.events.count(("bırak",)) == 1
    assert not thread.is_alive() and _renewal_threads() == [] and caplog.text == ""


@pytest.mark.parametrize("error", [LockNotOwnedError("süresi doldu"), TypeError("replace_ttl"), AttributeError("extend")])
def test_renewal_error_stops_thread_but_not_the_job(caplog, error):
    lock = Mock(acquire=Mock(return_value=True), extend=Mock(side_effect=error))
    ran = []
    with gpu_lock(client=_lock_client(lock), renew_interval=0.01):
        thread, = _renewal_threads()
        thread.join(5)
        assert not thread.is_alive()
        ran.append(True)
    assert ran == [True] and "yenileme durduruldu" in caplog.text
    lock.extend.assert_called_once_with(600, replace_ttl=True)
    lock.release.assert_called_once_with()


@pytest.mark.parametrize("timeout, interval", [(960, 320.0), (2, 1.0)])
def test_default_renewal_interval(monkeypatch, timeout, interval):
    thread = Mock()
    monkeypatch.setattr(gpulock.threading, "Thread", thread)
    with gpu_lock(timeout=timeout, client=_lock_client(Mock(acquire=Mock(return_value=True)))):
        assert thread.call_args.kwargs["args"][1:3] == (timeout, interval)
    thread.return_value.join.assert_called_once_with(timeout=2.0)


def test_lock_without_extend_is_not_renewed():
    lock = Mock(spec=["acquire", "release"], acquire=Mock(return_value=True))
    with gpu_lock(client=_lock_client(lock)):
        assert _renewal_threads() == []
    lock.release.assert_called_once_with()


def test_observation_lock_outlives_job_timeout():
    assert pipeline.OBSERVATION_LOCK_TTL >= 960 > jobs.OBSERVATION_JOB_TIMEOUT


# --------------------------------------------------------------------------- Ollama boşaltma ve proxy

class FakeClock:
    def __init__(self):
        self.now, self.sleeps = 1000.0, []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeOllama:
    """`/api/ps` yanıtlarını sırayla ver, sonuncusunu yinele."""

    def __init__(self, *loaded):
        self.loaded, self.gets, self.posts = list(loaded), 0, []

    def get(self, url, timeout):
        self.gets += 1
        names = self.loaded.pop(0) if len(self.loaded) > 1 else self.loaded[0]
        if isinstance(names, Exception):
            raise names
        return httpx.Response(200, json={"models": [{"name": n} for n in names]}, request=httpx.Request("GET", url))

    def post(self, url, json, timeout):
        self.posts.append(json)
        return httpx.Response(200, request=httpx.Request("POST", url))


def test_unload_waits_until_models_leave_vram(monkeypatch, caplog):
    clock = FakeClock()
    monkeypatch.setattr(gpulock, "time", clock)
    ollama = FakeOllama(["llm", "vlm"], ["llm", "vlm"], ["vlm"], ["başka"])
    assert unload_ollama_if_loaded(OLLAMA, http_client=ollama) == ["llm", "vlm"]
    assert ollama.gets == 4 and clock.sleeps == [0.25, 0.25]
    assert [p["keep_alive"] for p in ollama.posts] == [0, 0]
    assert "hâlâ" not in caplog.text


def test_unload_warns_and_gives_up_after_poll_timeout(monkeypatch, caplog):
    clock = FakeClock()
    monkeypatch.setattr(gpulock, "time", clock)
    assert unload_ollama_if_loaded(OLLAMA, http_client=FakeOllama(["llm"])) == ["llm"]
    assert sum(clock.sleeps) == pytest.approx(10.0)
    assert "hâlâ VRAM'de" in caplog.text and "llm" in caplog.text


def test_unload_survives_poll_error(caplog):
    ollama = FakeOllama(["llm"], httpx.ConnectError("koptu"))
    assert unload_ollama_if_loaded(OLLAMA, http_client=ollama) == ["llm"]
    assert "doğrulanamadı" in caplog.text


def test_local_ollama_requests_ignore_environment_proxy(monkeypatch):
    """Ortamdaki proxy yerel soruları ve fotoğrafları görmemeli. Gerçek httpx.Client ile, ağa çıkmadan."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://proxy.example:3128")
        monkeypatch.setenv(name.lower(), "http://proxy.example:3128")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    proxies, requests = [], []
    init = httpx.HTTPTransport.__init__

    def spy(self, *args, **kwargs):
        proxies.append(kwargs.get("proxy"))
        init(self, *args, **kwargs)

    def handle(self, request):
        requests.append(str(request.url))
        body = {"models": []} if request.method == "GET" else {"message": {"content": "yes"}}
        return httpx.Response(200, json=body)

    monkeypatch.setattr(httpx.HTTPTransport, "__init__", spy)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    httpx.Client().close()
    assert any(proxies)  # denetim: varsayılan istemci proxy'yi gerçekten kullanırdı
    proxies.clear()

    monkeypatch.setattr(llm, "gpu_lock", lambda **kwargs: nullcontext())
    assert unload_ollama_if_loaded(OLLAMA) == []
    prepared = llm.PreparedAnswer([1], "olgu", [], "yedek")
    assert llm.complete_answer("Nerede?", prepared)["answer"] == "yes"
    assert vlm.ask_on(Image.new("RGB", (20, 20)), Box(2, 2, 10, 10), "cup", "desk") is True
    assert requests == [f"{OLLAMA}/api/ps", f"{OLLAMA}/api/chat", f"{OLLAMA}/api/chat"]
    assert proxies and not any(proxies)


# --------------------------------------------------------------------------- LLM yanıtı

@pytest.mark.parametrize("text, expected", [
    ("<think>gizli</think> Masada.", "Masada."),
    ("Masada. <think>kesik düşünce", "Masada."),
    ("<think>yalnızca kesik düşünce", ""),
    ("<THINK>bir</THINK>Masada.<think>iki", "Masada."),
    ("Masada.<think>sonradan</think>", "Masada."),
    ("açılışsız düşünce</think> Masada.", "Masada."),
    ("<think>a <think>b</think> c</think> Masada.", "Masada."),
    ("  Masada. ", "Masada."),
])
def test_strip_thinking_removes_unclosed_block(text, expected):
    assert llm.strip_thinking(text) == expected


@pytest.fixture
def home(db_session):
    """Bir oda, masa ve masanın üstünde görülmüş termos."""
    room = Room(name="oda")
    desk = Anchor(room=room, name="masa", detector_prompt="desk")
    item = Item(name="termos", detector_prompt="thermos")
    db_session.add_all([desk, item])
    db_session.flush()
    obs = Observation(room_id=room.id, source=ObservationSource.manual, status="done")
    db_session.add(obs)
    db_session.flush()
    db_session.add(Sighting(item_id=item.id, observation_id=obs.id, anchor_id=desk.id, relation=Relation.on))
    db_session.commit()
    return SimpleNamespace(session=db_session, room=room, desk=desk, item=item, obs=obs)


def test_busy_gpu_answers_from_facts_without_llm(home, monkeypatch, ollama_post, caplog):
    lock = Mock(side_effect=GpuBusyError("dolu"))
    monkeypatch.setattr(llm, "gpu_lock", lock)
    result = llm.answer(home.session, "Termosum nerede?")
    lock.assert_called_once_with(required=True, wait_timeout=10.0)
    ollama_post.assert_not_called()
    assert result["answer"].startswith("termos: en son bugün") and "masa üstünde" in result["answer"]
    assert "LLM" not in result["answer"] and "GPU meşgul" in caplog.text
    assert result["items"] == [home.item.id] and len(result["evidences"]) == 1


@pytest.mark.parametrize("content, expected", [
    ("Termosun masada. <think>emin miyim", "Termosun masada."),
    ("<think>uzun uzun düşünüyorum", None), ("<think>kapandı</think>", None), ("   ", None),
])
def test_answer_never_shows_thinking_or_blank_text(home, monkeypatch, ollama_post, content, expected):
    monkeypatch.setattr(llm, "gpu_lock", lambda **kwargs: nullcontext())
    ollama_post.return_value.json.return_value = {"message": {"content": content}}
    prepared = llm.prepare_answer(home.session, "Termosum nerede?")
    assert llm.complete_answer("Termosum nerede?", prepared)["answer"] == (expected or prepared.fallback)
    assert prepared.fallback and "düşün" not in prepared.fallback


def test_question_without_known_item_skips_llm(home, monkeypatch):
    monkeypatch.setattr(llm, "gpu_lock", Mock(side_effect=AssertionError("LLM'e gidilmemeli")))
    result = llm.answer(home.session, "Uzay mekiği nerede?")
    assert result == {"answer": "Bu soruda kayıtlı bir eşya bulamadım.", "items": [], "facts": "", "evidences": []}


# --------------------------------------------------------------------------- API: oturum ömrü

@pytest.fixture
def client(db_session):
    main.app.dependency_overrides[get_session] = lambda: db_session
    try:
        yield TestClient(main.app)  # bağlam yöneticisi olmadan: lifespan (init_db) çalışmaz
    finally:
        main.app.dependency_overrides.clear()


AUDIO = {"audio": ("ses.wav", b"ses", "audio/wav")}


@pytest.mark.parametrize("override", [True, False], ids=["override", "get_session"])
def test_no_database_connection_is_held_while_models_run(tmp_path, monkeypatch, override):
    engine = create_engine(f"sqlite:///{tmp_path / 'oda.db'}")
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        room = Room(name="oda")
        session.add_all([Anchor(room=room, name="masa", detector_prompt="desk"),
                         Item(name="termos", detector_prompt="thermos")])
        session.commit()
    waits = []

    def transcribe(path, initial_prompt=None):
        assert initial_prompt == "termos, masa, oda"
        waits.append(("whisper", engine.pool.checkedout()))
        return "Termosum masanın üstünde"

    def complete(question, prepared):
        waits.append(("llm", engine.pool.checkedout()))
        return {"answer": prepared.fallback, "items": prepared.items, "facts": prepared.facts, "evidences": []}

    def overridden():
        with factory() as session:
            yield session

    monkeypatch.setattr(jobs, "run_transcription", transcribe)
    monkeypatch.setattr(llm, "complete_answer", complete)
    monkeypatch.setattr(db, "SessionLocal", Mock(side_effect=AssertionError("override kullanılmalı")) if override else factory)
    if override:
        monkeypatch.setitem(main.app.dependency_overrides, get_session, overridden)
    api = TestClient(main.app)
    try:
        assert api.post("/ask", json={"question": "Termosum nerede?"}).json()["answer"] == "termos: hiç görülmedi."
        note = api.post("/voice/note", files=AUDIO)
        assert note.status_code == 200 and note.json()["relation"] == "on"
        voice = api.post("/voice/ask", files=AUDIO).json()
        assert voice["transcript"] == "Termosum masanın üstünde" and "masa üstünde" in voice["answer"]
        assert waits == [("llm", 0), ("whisper", 0), ("whisper", 0), ("llm", 0)]
        assert engine.pool.checkedout() == 0
    finally:
        engine.dispose()


def test_rejected_voice_note_closes_session(monkeypatch):
    events = []

    def overridden():
        events.append("aç")
        try:
            yield Mock(scalars=Mock(return_value=[]), execute=Mock(return_value=[]))
        finally:
            events.append("kapat")

    monkeypatch.setitem(main.app.dependency_overrides, get_session, overridden)
    monkeypatch.setattr(jobs, "run_transcription", lambda path: events.append("whisper") or "anlamsız")
    monkeypatch.setattr(main, "_save_voice_note", Mock(side_effect=main.HTTPException(422, "olmadı")))
    assert TestClient(main.app).post("/voice/note", files=AUDIO).status_code == 422
    assert events == ["aç", "kapat", "whisper", "aç", "kapat"]


# --------------------------------------------------------------------------- VLM süre bütçesi

DESK = Box(0, 100, 150, 180)
ON_DESK = Box(20, 70, 50, 110)  # geometri "üstünde" der
SHELF = Box(155, 10, 195, 90)


@pytest.fixture
def scene(db_session, monkeypatch):
    """Masa ve kitaplık; geometrinin kesin bulduğu telefon, VLM'e sorulacak iki eşya, kitap ve tespit edilmeyen saat."""
    settings = Settings(
        _env_file=None, support_prompts=[], distractor_prompts=[], max_image_side=400, vlm_missing_items_enabled=True,
        media_dir=get_settings().media_dir, vlm_budget_seconds=100,
    )
    folder = Path(settings.media_dir) / "observations"
    folder.mkdir(parents=True)
    path = folder / "oda.png"
    Image.new("RGB", (200, 200)).save(path)
    room = Room(name="oda")
    names = {"telefon": "phone", "kupa": "cup", "kalem": "pen", "Devlet": "book", "saat": "watch"}
    items = {name: Item(name=name, detector_prompt=prompt) for name, prompt in names.items()}
    db_session.add_all([
        Anchor(room=room, name="masa", detector_prompt="desk"),
        Anchor(room=room, name="kitaplık", detector_prompt="bookshelf", shelf_levels=2), *items.values(),
    ])
    db_session.flush()
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path=str(path))
    db_session.add(obs)
    db_session.commit()

    detections = [
        Detection("desk", DESK, 0.9), Detection("bookshelf", SHELF, 0.9), Detection("phone", ON_DESK, 0.8),
        Detection("cup", Box(60, 110, 90, 170), 0.8), Detection("pen", Box(100, 145, 130, 175), 0.8),
    ]
    clock = FakeClock()
    v = Mock()
    v.detect.side_effect = lambda image, prompts, **kwargs: [d for d in detections if d.prompt in prompts]
    v.depth_map.return_value = None
    monkeypatch.setattr(vlm, "time", clock)
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)
    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    monkeypatch.setattr(pipeline, "gpu_lock", lambda **kwargs: nullcontext())
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", Mock())
    monkeypatch.setattr(pipeline, "has_vertical_spines", Mock(return_value=False))

    def vlm_call(answer):
        def run(*args, **kwargs):
            clock.now += s.seconds_per_call
            return answer(call.call_count)
        call = Mock(side_effect=run)
        return call

    s = SimpleNamespace(session=db_session, settings=settings, obs=obs, v=v, clock=clock, seconds_per_call=60, path=path)
    s.ask, s.scan = vlm_call(lambda n: True), vlm_call(lambda n: {"watch": "desk"})
    s.read = vlm_call(lambda n: ["Devlet"] if n % 2 else [])  # iki raflı kitaplığın yalnızca ilk okunan rafında
    for name, call in (("ask_on", s.ask), ("read_book_spines", s.read), ("find_missing_items", s.scan)):
        monkeypatch.setattr(pipeline, name, call)

    def run(frames=None):
        if frames:
            obs.source = ObservationSource.video
            db_session.commit()
            images = [Image.new("RGB", (200, 200)) for _ in range(frames)]
            monkeypatch.setattr(pipeline, "extract_keyframes", Mock(return_value=images))
            monkeypatch.setattr(pipeline, "read_creation_time", lambda path: None)
        pipeline.process_observation(obs.id)
        rows = db_session.scalars(select(Sighting).where(Sighting.observation_id == obs.id))
        return {sg.item.name: sg.relation for sg in rows}

    s.run = run
    return s


@pytest.mark.parametrize("frames", [None, 3], ids=["foto", "video"])
def test_vlm_budget_covers_all_stages(scene, frames):
    """Bütçe yeterken konum doğrulama, kitap okuma ve eksik eşya taraması çalışır."""
    scene.seconds_per_call = 1
    assert scene.run(frames) == {
        "telefon": Relation.on, "kupa": Relation.on, "kalem": Relation.on, "Devlet": Relation.inside, "saat": Relation.on,
    }
    assert scene.ask.called and scene.read.called and scene.scan.called


@pytest.mark.parametrize("frames", [None, 3], ids=["foto", "video"])
def test_exhausted_vlm_budget_keeps_ready_results(scene, caplog, frames):
    """100 sn'lik bütçe 60'ar sn süren iki çağrıda biter. Geometri ve bu iki yanıt kaydedilir, kalanlar atlanır."""
    rows = scene.run(frames)
    assert scene.obs.status == "done" and scene.obs.error is None
    assert rows["telefon"] == Relation.on
    assert scene.ask.call_count == 2
    # Videoda sorular kare kare ilerler: ilk karede iki eşya da yanıt alır.
    assert rows == {"telefon": Relation.on, "kupa": Relation.on, "kalem": Relation.on}
    scene.read.assert_not_called()
    scene.scan.assert_not_called()
    assert caplog.text.count("VLM süre bütçesi (100 sn) doldu") == 1


@pytest.mark.parametrize("frames", [None, 3], ids=["foto", "video"])
def test_zero_vlm_budget_saves_geometry_only(scene, frames):
    scene.settings.vlm_budget_seconds = 0
    assert scene.run(frames) == {"telefon": Relation.on}  # doğrulanmamış kutu tahmini konum diye yazılmaz
    for call in (scene.ask, scene.read, scene.scan):
        call.assert_not_called()


def test_budget_ending_between_shelf_bands_keeps_read_books(scene):
    scene.settings.vlm_budget_seconds = 150  # iki soru (120 sn) ve bir raf bandı
    rows = scene.run()
    assert scene.read.call_count == 1 and rows["Devlet"] == Relation.inside
    scene.scan.assert_not_called()


def test_vlm_request_timeout_is_clamped_to_remaining_budget(monkeypatch, ollama_post):
    clock = FakeClock()
    monkeypatch.setattr(vlm, "time", clock)
    ollama_post.return_value.json.return_value = {"message": {"content": "yes"}}
    cloud = Mock(return_value="yes")
    monkeypatch.setattr(cloud_ai, "chat_completion", cloud)
    assert vlm._chat("jpeg", "soru", 5) == "yes"
    with vlm.vlm_budget(200):
        vlm._chat("jpeg", "soru", 5)
        clock.now += 170
        vlm._chat("jpeg", "soru", 5)
        monkeypatch.setattr(vlm, "get_settings", lambda: Settings(_env_file=None, vlm_provider="openai_compat", cloud_api_key="x"))
        vlm._chat("jpeg", "soru", 5)
        clock.now += 30
        assert vlm.vlm_budget_exhausted() and vlm._chat("jpeg", "soru", 5) is None
    assert [c.kwargs["timeout"] for c in ollama_post.call_args_list] == [180, 180, 30]
    assert [c.kwargs["timeout"] for c in cloud.call_args_list] == [30]
    assert not vlm.vlm_budget_exhausted()  # blok bitince ölçüm araçları yine sınırsız


def test_vlm_budget_setting(monkeypatch):
    monkeypatch.delenv("VLM_BUDGET_SECONDS", raising=False)
    assert Settings().vlm_budget_seconds == 300.0 < jobs.OBSERVATION_JOB_TIMEOUT
    monkeypatch.setenv("VLM_BUDGET_SECONDS", "45.5")
    assert Settings().vlm_budget_seconds == 45.5
    with pytest.raises(ValueError):
        Settings(vlm_budget_seconds=-1)


# --------------------------------------------------------------------------- iş süresi dolunca

def test_job_timeout_during_vlm_fails_observation_and_propagates(scene):
    scene.ask.side_effect = JobTimeoutException("süre doldu")
    with pytest.raises(JobTimeoutException):
        scene.run()
    assert scene.obs.status == "failed" and "süre doldu" in scene.obs.error


def test_job_timeout_while_saving_error_is_not_swallowed(scene, monkeypatch):
    scene.v.detect.side_effect = RuntimeError("model hatası")
    commit = scene.session.commit

    def fail_saving_error():
        if scene.obs.status == "processing":
            return commit()
        assert scene.obs.status == "failed"
        raise JobTimeoutException("süre doldu")

    monkeypatch.setattr(scene.session, "commit", fail_saving_error)
    with pytest.raises(JobTimeoutException):
        pipeline.process_observation(scene.obs.id)
    assert scene.v.detect.called


@pytest.mark.parametrize("name", ["pipeline", "vlm", "vision", "speech"])
def test_broad_except_blocks_never_swallow_job_timeout(name):
    """Worker'daki her `except Exception` ya JobTimeoutException'ı önceden ayırmalı ya da hatayı yeniden yükseltmeli."""
    tree = ast.parse((REPO / "backend/app/worker" / f"{name}.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Try):
            continue
        reraised = False
        for handler in node.handlers:
            caught = ast.unparse(handler.type) if handler.type else "BaseException"
            always_raises = isinstance(handler.body[-1], ast.Raise)
            if caught == "JobTimeoutException" and always_raises:
                reraised = True
            if caught in ("Exception", "BaseException"):
                assert reraised or always_raises, f"{name}.py:{handler.lineno}"


# --------------------------------------------------------------------------- gözlem hata metni

@pytest.mark.parametrize("media_dir, error, expected", [
    ("/data/media", OSError("cannot identify image file '/data/media/observations/a b.heic'"),
     """OSError("cannot identify image file '<media>/observations/a b.heic'")"""),
    ("/data/media", RuntimeError("yol=/data/media2/gizli/a.jpg yol:/data/media"), "RuntimeError('yol=a.jpg yol:<media>')"),
    ("/data/media", RuntimeError("/root/.cache/weights/yoloe.pt yok, http://localhost:11434/api/ps 1/2 ve/veya"),
     "RuntimeError('yoloe.pt yok, http://localhost:11434/api/ps 1/2 ve/veya')"),
    ("./data/media", RuntimeError("'data/media/observations/a.jpg' yok"), """RuntimeError("'<media>/observations/a.jpg' yok")"""),
    ("/data/media", OSError(r"cannot identify image file 'C:\\Users\\Ada\\Resimler\\a.jpg'"),
     """OSError("cannot identify image file 'a.jpg'")"""),
    (".", RuntimeError("videodan okunabilir kare çıkarılamadı\n"), r"RuntimeError('videodan okunabilir kare çıkarılamadı\n')"),
])
def test_mask_local_paths(media_dir, error, expected):
    assert media.mask_local_paths(repr(error), media_dir) == expected


def test_observation_error_hides_local_paths(scene):
    scene.path.write_bytes(b"bozuk")
    with pytest.raises(OSError):
        pipeline.process_observation(scene.obs.id)
    assert scene.obs.status == "failed"
    assert "UnidentifiedImageError" in scene.obs.error and "<media>/observations/oda.png" in scene.obs.error
    assert media._slashes(scene.settings.media_dir) not in media._slashes(scene.obs.error)


def test_reprocessed_observation_clears_previous_error(scene):
    scene.obs.status, scene.obs.error = "failed", "önceki hata"
    scene.session.commit()
    scene.settings.vlm_budget_seconds = 0
    scene.run()
    assert (scene.obs.status, scene.obs.error) == ("done", None)


# --------------------------------------------------------------------------- Host ve Origin denetimi

@pytest.mark.parametrize("host, status", [
    ("localhost", 200), ("127.0.0.1", 200), ("127.0.0.1:8000", 200), ("localhost:8000", 200), ("testserver", 200),
    ("evil.example", 400), ("evil.example:8000", 400), ("localhost.evil.example", 400), ("192.168.1.5:8000", 400),
])
def test_trusted_host(client, host, status):
    assert client.get("/rooms", headers={"Host": host}).status_code == status


@pytest.mark.parametrize("headers, allowed", [
    ({}, True),
    ({"Origin": "http://127.0.0.1:8000"}, True),
    ({"Origin": "http://localhost:8000", "Sec-Fetch-Site": "same-origin"}, True),
    ({"Origin": "https://LOCALHOST"}, True),
    ({"Sec-Fetch-Site": "none"}, True),
    ({"Origin": "https://evil.example"}, False),
    ({"Origin": "null"}, False),
    ({"Origin": ""}, False),
    ({"Origin": "http://localhost.evil.com"}, False),
    ({"Origin": "http://localhost@evil.example"}, False),
    ({"Origin": "file://localhost"}, False),
    ({"Origin": "http://[bozuk"}, False),
    ({"Sec-Fetch-Site": "cross-site"}, False),
    ({"Sec-Fetch-Site": "Cross-Site", "Origin": "http://localhost:8000"}, False),
])
def test_cross_site_writes_are_rejected(client, db_session, headers, allowed):
    response = client.post("/rooms", json={"name": "salon"}, headers=headers)
    assert response.status_code == (200 if allowed else 403)
    assert db_session.query(Room).count() == int(allowed)
    if not allowed:
        assert response.json() == {"detail": "başka bir siteden gelen istek reddedildi"}
    # Okuma istekleri engellenmez: yanıtı zaten tarayıcının aynı kaynak kuralı korur.
    assert client.get("/rooms", headers=headers).status_code == 200


def test_cross_site_delete_is_rejected_before_routing(client):
    assert client.delete("/items/1/references/1", headers={"Origin": "https://evil.example"}).status_code == 403
    assert client.delete("/items/1/references/1").status_code == 404


# --------------------------------------------------------------------------- ayarlar ve bulut başlıkları

@pytest.mark.parametrize("value", ["Europe/Istambul", "", "../etc/passwd", "UTC+3"])
def test_invalid_timezone_is_rejected_at_startup(monkeypatch, value):
    monkeypatch.setenv("TIMEZONE", value)
    with pytest.raises(ValueError, match="TIMEZONE geçerli bir saat dilimi olmalı"):
        Settings()


def test_valid_timezone():
    assert Settings(timezone="UTC").timezone == "UTC"


@pytest.mark.parametrize("value, expected", [
    ("Visroom Görsel Hafıza", "Visroom Gorsel Hafiza"), ("ĞÜŞİÖÇ ğüşıöç", "GUSIOC gusioc"),
    ("Visroom\r\nX-Gizli: 1", "Visroom X-Gizli: 1"), (" Visroom\t\x00 ev ", "Visroom ev"), ("视觉", ""),
])
def test_ascii_header_value(value, expected):
    assert cloud_ai.ascii_header_value(value) == expected


def test_turkish_app_title_can_be_sent(monkeypatch):
    sent = []

    def handle(self, request):
        sent.append(request.headers)
        return httpx.Response(200, json={"choices": [{"message": {"content": "tamam"}}]})

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    settings = Settings(cloud_api_key="x", cloud_app_title="Visroom Görsel Hafıza", cloud_http_referer="https://ornek.org")
    assert cloud_ai.chat_completion([], model="m", settings=settings) == "tamam"
    assert sent[0]["x-title"] == "Visroom Gorsel Hafiza" and sent[0]["http-referer"] == "https://ornek.org"


@pytest.mark.parametrize("value", ["https://a.org\r\nX-Gizli: 1", "https://a.org\n", "https://a\x00.org", "https://örnek.org"])
def test_referer_with_unsafe_characters_is_rejected(value):
    with pytest.raises(ValueError, match="CLOUD_HTTP_REFERER"):
        Settings(cloud_http_referer=value)


# --------------------------------------------------------------------------- görsel uçları

@pytest.fixture
def reference(home):
    """Kayıtlı referans fotoğrafı ve önizleme adresi."""
    media._cached_thumbnail.cache_clear()
    path = Path(get_settings().media_dir) / "references" / "termos.png"
    path.parent.mkdir(parents=True)
    Image.new("RGB", (40, 30), "red").save(path)
    ref = ItemReference(item_id=home.item.id, image_path=str(path))
    home.session.add(ref)
    home.session.commit()
    yield SimpleNamespace(row=ref, path=path, url=f"/items/{home.item.id}/references/{ref.id}/image")
    media._cached_thumbnail.cache_clear()


@pytest.mark.parametrize("limit, status", [(500, 404), (1000, 200), (1200, 200)])
def test_decompression_bomb_is_404_and_large_photo_is_served(client, reference, monkeypatch, limit, status):
    """1200 piksellik görsel: sınırın iki katını aşınca bomba, sınırla iki katı arasında yalnızca uyarıdır."""
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", limit)
    response = client.get(reference.url)
    assert response.status_code == status
    if status == 404:
        assert response.json() == {"detail": "referans fotoğrafı okunamadı"}


@pytest.mark.parametrize("damage", ["heif", "yarım jpeg", "boş"])
def test_corrupt_image_is_404(client, reference, home, damage):
    path = reference.path.with_suffix(".heic" if damage == "heif" else ".jpg")
    image = Image.effect_noise((200, 200), 80).convert("RGB")
    if damage == "heif":
        pillow_heif.from_pillow(image).save(path)
        data = path.read_bytes()
        path.write_bytes(data[:len(data) // 2])
    else:
        image.save(path)
        path.write_bytes(path.read_bytes()[:2000] if damage == "yarım jpeg" else b"")
    reference.row.image_path = str(path)
    home.session.commit()
    assert client.get(reference.url).status_code == 404


@pytest.mark.parametrize("error", [
    Image.DecompressionBombError(), RuntimeError(), EOFError(), OSError(), ValueError(), SyntaxError(),
])
def test_thumbnail_errors_share_one_type(reference, monkeypatch, error):
    monkeypatch.setattr(media, "open_media_image", Mock(side_effect=error))
    with pytest.raises(media.MediaReadError):
        media.render_jpeg_thumbnail(reference.path)


def test_thumbnail_cache_hits_and_refreshes_when_file_changes(client, reference, monkeypatch):
    opened = Mock(wraps=media.open_media_image)
    monkeypatch.setattr(media, "open_media_image", opened)
    first = client.get(reference.url)
    assert client.get(reference.url).content == first.content and opened.call_count == 1
    media.render_jpeg_thumbnail(reference.path.resolve(), max_side=20)
    assert opened.call_count == 2  # farklı boyut ayrı önbelleklenir

    stat = reference.path.stat()
    Image.new("RGB", (40, 30), "blue").save(reference.path)
    os.utime(reference.path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    changed = client.get(reference.url)
    assert opened.call_count == 3 and changed.status_code == 200 and changed.content != first.content
    assert media._cached_thumbnail.cache_info().maxsize == 128


# --------------------------------------------------------------------------- kuyruk hataları

REDIS_DOWN = RedisConnectionError("Redis yok")


@pytest.mark.parametrize("url, field, name", [
    ("/observations", "image", "oda.jpg"), ("/observations/video", "video", "oda.mp4"),
])
def test_observation_is_failed_not_queued_when_redis_is_down(client, home, monkeypatch, url, field, name):
    monkeypatch.setattr(jobs, "enqueue_observation", Mock(side_effect=REDIS_DOWN))
    response = client.post(url, data={"room_id": home.room.id}, files={field: (name, b"veri")})
    assert response.status_code == 503 and "kuyruğuna ulaşılamadı" in response.json()["detail"]
    home.session.expire_all()
    obs = home.session.scalars(select(Observation).order_by(Observation.id.desc())).first()
    assert obs.id != home.obs.id and obs.status == "failed" and "kuyruğuna ulaşılamadı" in obs.error
    assert Path(obs.image_path).is_file()
    assert client.get(f"/observations/{obs.id}").json()["status"] == "failed"


def _counts(session):
    return [session.query(model).count() for model in (Item, ItemReference, Sighting, Observation)]


def _reference_files():
    return list((Path(get_settings().media_dir) / "references").glob("*"))


def test_create_item_is_undone_when_redis_is_down(client, home, monkeypatch):
    """Yarım kalan eşya yeniden denemede ikinci kez kaydedilirdi: konumu ve fotoğrafıyla birlikte geri alınır."""
    before = _counts(home.session)
    enqueue = Mock(side_effect=REDIS_DOWN)
    monkeypatch.setattr(jobs, "enqueue_reference", enqueue)
    form = {"name": "cüzdan", "detector_prompt": "wallet", "room_id": home.room.id, "where": "masanın üstünde"}
    response = client.post("/items", data=form, files={"image": ("a.jpg", b"veri")})
    assert response.status_code == 503 and "geri alındı" in response.json()["detail"]
    assert _counts(home.session) == before and _reference_files() == []
    enqueue.side_effect = None
    assert client.post("/items", data=form, files={"image": ("a.jpg", b"veri")}).status_code == 200
    assert _counts(home.session) == [n + 1 for n in before]


def test_add_reference_is_undone_when_redis_is_down(client, home, monkeypatch):
    before = _counts(home.session)
    monkeypatch.setattr(jobs, "enqueue_reference", Mock(side_effect=REDIS_DOWN))
    response = client.post(f"/items/{home.item.id}/references", files={"image": ("a.jpg", b"veri")})
    assert response.status_code == 503
    assert _counts(home.session) == before and _reference_files() == []


def test_reference_kept_when_undo_fails(client, home, monkeypatch, caplog):
    """Geri alma da başarısızsa kayıt ile dosya birlikte kalır, yanıt yine 503'tür."""
    monkeypatch.setattr(jobs, "enqueue_reference", Mock(side_effect=REDIS_DOWN))
    with monkeypatch.context() as broken:
        broken.setattr(home.session, "execute", Mock(side_effect=OperationalError("DELETE", {}, Exception("kilitli"))))
        response = client.post(f"/items/{home.item.id}/references", files={"image": ("a.jpg", b"veri")})
    assert response.status_code == 503 and "silip yeniden ekleyin" in response.json()["detail"]
    assert home.session.query(ItemReference).count() == len(_reference_files()) == 1
    assert "geri alınamadı" in caplog.text


@pytest.fixture
def voice_job(monkeypatch):
    redis, queue = Mock(), Mock()
    job = queue.return_value.enqueue.return_value
    job.is_finished = job.is_failed = False
    monkeypatch.setattr(jobs, "Redis", redis)
    monkeypatch.setattr(jobs, "Queue", queue)
    yield job
    queue.assert_called_once_with("voice", connection=redis.from_url.return_value)
    redis.from_url.return_value.close.assert_called_once_with()


def test_general_jobs_stay_on_default_queue(monkeypatch):
    redis, queue = Mock(), Mock()
    monkeypatch.setattr(jobs, "Redis", redis)
    monkeypatch.setattr(jobs, "Queue", queue)
    jobs.enqueue_references([])
    redis.from_url.assert_not_called()
    jobs.enqueue_observation(1)
    jobs.enqueue_reference(2)
    jobs.enqueue_references([3, 4, 5])
    assert [call.args for call in queue.call_args_list] == [("visroom",), ("visroom",), ("visroom",)]
    assert queue.return_value.enqueue.call_args_list == [
        (("app.worker.pipeline.process_observation", 1), {"job_timeout": jobs.OBSERVATION_JOB_TIMEOUT}),
        (("app.worker.pipeline.embed_reference", 2), {"job_timeout": 300}),
        (("app.worker.pipeline.embed_references", [3, 4, 5]), {"job_timeout": 390}),
    ]
    # Yanıt vermeyen Redis isteği sonsuza kadar bekletmesin, 503 dönebilsin.
    assert all(call.kwargs == {"socket_connect_timeout": 2, "socket_timeout": 5} for call in redis.from_url.call_args_list)


def test_enqueue_setup_batches_references_first_and_scales_timeout(monkeypatch):
    q = Mock()
    q.prepare_data.side_effect = lambda name, *, args, timeout: (name, args, timeout)
    created = [Mock(), Mock()]
    q.enqueue_many.return_value = created
    monkeypatch.setattr(jobs, "queue", Mock(return_value=q))

    assert jobs.enqueue_setup([], [], 9) == []
    jobs.queue.assert_not_called()

    returned = jobs.enqueue_setup([4, 5, 6, 7], [10, 11], 9)
    assert returned == created
    q.enqueue_many.assert_called_once_with([
        ("app.worker.pipeline.embed_references", ([4, 5, 6, 7], 9), 420),
        ("app.worker.pipeline.process_observation", (10, 9), jobs.OBSERVATION_JOB_TIMEOUT),
        ("app.worker.pipeline.process_observation", (11, 9), jobs.OBSERVATION_JOB_TIMEOUT),
    ])
    for job in returned:
        jobs.cancel_job(job)
        job.cancel.assert_called_once_with()

    q.enqueue_many.reset_mock()
    jobs.enqueue_setup([], [10], 9)
    q.enqueue_many.assert_called_once_with([
        ("app.worker.pipeline.process_observation", (10, 9), jobs.OBSERVATION_JOB_TIMEOUT),
    ])


@pytest.mark.parametrize("cancel_error", [None, REDIS_DOWN, InvalidJobOperation("zaten iptal")])
def test_voice_timeout_cancels_job_and_returns_504(client, voice_job, monkeypatch, cancel_error):
    get_settings().whisper_timeout = 0
    voice_job.cancel.side_effect = cancel_error
    response = client.post("/voice/ask", files=AUDIO)
    assert response.status_code == 504 and response.json()["detail"] == "ses işleme zaman aşımına uğradı"
    voice_job.cancel.assert_called_once_with()


@pytest.mark.parametrize("error", [NoSuchJobError("yok"), InvalidJobOperation("durum yok"), REDIS_DOWN])
def test_lost_voice_job_returns_503(client, voice_job, error):
    voice_job.refresh.side_effect = error
    response = client.post("/voice/ask", files=AUDIO)
    assert response.status_code == 503 and response.json()["detail"] == "ses işleme servisi şu an yanıt veremedi"
    voice_job.cancel.assert_not_called()


# --------------------------------------------------------------------------- N+1

def test_observation_sightings_query_count_is_constant(client, home):
    obs_id = home.obs.id

    def queries():
        home.session.expire_all()
        statements = []
        listener = lambda conn, cursor, statement, *args: statements.append(statement)  # noqa: E731
        engine = home.session.get_bind()
        event.listen(engine, "before_cursor_execute", listener)
        try:
            rows = client.get(f"/observations/{obs_id}/sightings").json()
        finally:
            event.remove(engine, "before_cursor_execute", listener)
        return rows, len(statements)

    rows, single = queries()
    assert [row["item"] for row in rows] == ["termos"] and single == 2  # gözlem denetimi, eşya ve çapayla görülmeler
    for i in range(5):
        anchor = Anchor(room_id=home.room.id, name=f"sehpa {i}", detector_prompt="stool")
        item = Item(name=f"eşya {i}", detector_prompt="cup")
        home.session.add(Sighting(item=item, anchor=anchor, observation_id=home.obs.id, relation=Relation.on))
    home.session.commit()
    rows, many = queries()
    assert len(rows) == 6 and {row["anchor"] for row in rows} == {"masa", *(f"sehpa {i}" for i in range(5))}
    assert many == single


# --------------------------------------------------------------------------- medya temizliği

NOW = datetime(2025, 6, 1, 12, tzinfo=timezone.utc)
OLD = NOW - timedelta(days=60)


def _media_file(relative, *, age=7200, data=b"veri"):
    path = Path(get_settings().media_dir) / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    stamp = NOW.timestamp() - age
    os.utime(path, (stamp, stamp))
    return path


@pytest.mark.parametrize("dry_run", [True, False])
def test_orphan_cleanup_only_touches_old_unreferenced_voice_and_evidence(home, dry_run):
    root = Path(get_settings().media_dir)
    orphans = [_media_file("voice/eski.wav"), _media_file("evidence/obs9_item9.jpg", data=b"12")]
    kept = [
        _media_file("voice/yeni.wav", age=600), _media_file("evidence/yeni.jpg", age=3600),  # tam 1 saat: henüz eski değil
        _media_file("references/sahipsiz.jpg"), _media_file("observations/sahipsiz.jpg"), _media_file("sahipsiz.jpg"),
    ]
    used = [_media_file(f"evidence/{name}.jpg") for name in ("gorulme", "gozlem", "referans", "konteyner")]
    sg = home.session.scalars(select(Sighting)).one()
    sg.evidence_path = str(used[0])
    home.obs.image_path = str(used[1])
    home.session.add_all([
        ItemReference(item_id=home.item.id, image_path=str(used[2])),
        # Komut konteyner dışında çalışınca kayıttaki yol bu makinede bulunmaz, dosya yine de sahipsiz değildir.
        Observation(source=ObservationSource.photo, status="done", image_path="/baska/media/evidence/konteyner.jpg"),
    ])
    home.session.commit()
    report = cleanup_media(home.session, media_dir=root, clean_orphans=True, dry_run=dry_run, now=NOW)
    assert report == CleanupReport(orphan_files=2, orphan_bytes=6)
    assert all(path.exists() == dry_run for path in orphans)
    assert all(path.exists() for path in [*kept, *used])
    assert sg.evidence_path == str(used[0]) and home.obs.image_path == str(used[1])


def test_orphan_cleanup_is_opt_in_and_age_is_configurable(home):
    path = _media_file("voice/eski.wav", age=100)
    root = get_settings().media_dir
    assert cleanup_media(home.session, media_dir=root, retention_days=30, now=NOW) == CleanupReport()
    assert cleanup_media(home.session, media_dir=root, clean_orphans=True, now=NOW) == CleanupReport()
    assert path.exists()
    report = cleanup_media(home.session, media_dir=root, clean_orphans=True, orphan_min_age_seconds=60, now=NOW)
    assert report == CleanupReport(orphan_files=1, orphan_bytes=4) and not path.exists()


def test_orphan_that_cannot_be_deleted_is_reported(home, monkeypatch):
    _media_file("voice/kilitli.wav")
    monkeypatch.setattr(Path, "unlink", Mock(side_effect=PermissionError("kilitli")))
    report = cleanup_media(home.session, media_dir=get_settings().media_dir, clean_orphans=True, now=NOW)
    assert report == CleanupReport(errors=1)


@pytest.mark.parametrize("dry_run", [True, False])
def test_missing_files_of_expired_rows_are_cleared(home, dry_run):
    root = Path(get_settings().media_dir)
    root.mkdir()
    session = home.session

    def observation(name, status="done", created_at=OLD):
        row = Observation(source=ObservationSource.photo, status=status, created_at=created_at, image_path=str(root / name))
        session.add(row)
        session.flush()
        return row

    def sighting(obs, name, seen_at):
        row = Sighting(item_id=home.item.id, observation_id=obs.id, anchor_id=home.desk.id, relation=Relation.on,
                       seen_at=seen_at, evidence_path=str(root / "evidence" / name))
        session.add(row)
        return row

    session.query(Sighting).delete()
    lost = observation("observations/kayip.jpg")
    failed = observation("observations/hata.mp4", status="failed")
    queued, processing = observation("kuyruk.jpg", "queued"), observation("isleniyor.jpg", "processing")
    recent = observation("yeni.jpg", created_at=NOW)
    shared = observation("references/referans.jpg")  # references/ altına hiç dokunulmaz
    outside = observation("x.jpg")
    outside.image_path = str(root.parent / "disarida.jpg")
    old = sighting(lost, "eski.jpg", OLD)
    active = sighting(queued, "kuyruk.jpg", OLD)
    last = sighting(lost, "son.jpg", OLD + timedelta(days=1))  # eşyanın son bilinen konumu
    session.commit()

    report = cleanup_media(session, media_dir=root, retention_days=30, now=NOW, dry_run=dry_run)
    assert report == CleanupReport(missing_paths=3)
    session.expire_all()
    for row in (lost, failed):
        assert (row.image_path is None) == (not dry_run)
    assert (old.evidence_path is None) == (not dry_run)
    assert all(row.image_path for row in (queued, processing, recent, shared, outside))
    assert active.evidence_path and last.evidence_path


def test_missing_media_directory_does_not_clear_paths(home, tmp_path):
    """Yanlış MEDIA_DIR ile çalıştırılan komut geçerli kayıtların yolunu silmemeli."""
    home.obs.image_path, home.obs.created_at = str(tmp_path / "yok" / "a.jpg"), OLD
    home.session.commit()
    assert cleanup_media(home.session, media_dir=tmp_path / "yok", retention_days=30, now=NOW) == CleanupReport()
    assert home.obs.image_path


def test_cleanup_cli_orphans(home, monkeypatch, capsys):
    monkeypatch.setattr(medya_temizle, "SessionLocal", lambda: nullcontext(home.session))
    path = _media_file("voice/eski.wav")  # 2025: gerçek saate göre de eski
    assert medya_temizle.main([]) == 0
    assert "kapalı" in capsys.readouterr().out
    assert medya_temizle.main(["--orphans", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "1 dosya (4 bayt) silinebilir (önizleme)" in output and "günden eski" not in output and path.exists()
    assert medya_temizle.main(["--orphans", "--days", "30"]) == 0
    output = capsys.readouterr().out
    assert "30 günden eski 0 dosya" in output and "1 dosya (4 bayt) silindi" in output and not path.exists()


# --------------------------------------------------------------------------- docker-compose.yml

@pytest.fixture(scope="module")
def compose():
    return yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))


def test_compose_ports_stay_local(compose):
    services = compose["services"]
    assert set(services) == {"db", "redis", "api", "worker", "ollama"}
    assert "ports" not in services["redis"] and "ports" not in services["worker"]
    ports = [port for service in services.values() for port in service.get("ports", [])]
    assert len(ports) == 3 and all(port.startswith("127.0.0.1:") for port in ports)


def test_compose_services_survive_restart(compose):
    services = compose["services"]
    assert {service["restart"] for service in services.values()} == {"unless-stopped"}
    assert services["redis"]["command"] == "redis-server --appendonly yes"
    assert services["redis"]["volumes"] == ["redisdata:/data"] and "redisdata" in compose["volumes"]


def test_compose_voice_queue_has_priority(compose):
    assert compose["services"]["worker"]["command"].split()[-2:] == [jobs.VOICE_QUEUE, jobs.QUEUE_NAME]


def test_compose_keeps_single_ollama_model(compose):
    assert compose["services"]["ollama"]["environment"]["OLLAMA_MAX_LOADED_MODELS"] == "1"


def test_compose_mounts_code_read_only_and_limits_api_data(compose):
    api, worker = (compose["services"][name] for name in ("api", "worker"))
    code = ["./backend/app:/srv/app:ro", "./backend/alembic.ini:/srv/alembic.ini:ro", "./backend/alembic:/srv/alembic:ro"]
    assert api["volumes"] == [*code, "./web:/srv/web:ro", "./data/media:/data/media"]
    assert worker["volumes"] == [*code, "./data:/data", "models:/root/.cache"]
    assert api["env_file"] == worker["env_file"] == [{"path": ".env", "required": False}]

"""Görev 1.2: 8 GB VRAM koruması. GPU, Redis ve Ollama gerektirmez (hepsi sahte nesnelerle)."""

import sys
import types
from contextlib import contextmanager, nullcontext
from unittest import mock

import httpx
import numpy as np
import pytest
from PIL import Image
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import LockNotOwnedError

from app import gpulock, llm
from app.gpulock import LOCK_NAME, gpu_lock, unload_ollama_if_loaded
from app.spatial import Box
from app.worker import pipeline, vision as vision_mod, vlm
from app.worker.vision import Vision

OLLAMA = "http://localhost:11434"


# --- Vision boşaltma ---

def _loaded_vision() -> Vision:
    v = Vision()
    v._detector, v._detector_classes = object(), ("cup",)
    v._depth = object()
    v._embedder = object()
    return v


def test_unload_detector_only_drops_detector():
    v = _loaded_vision()
    with mock.patch.object(vision_mod.gc, "collect") as collect:
        v.unload_detector()
    assert v._detector is None and v._detector_classes == ()
    assert v._depth is not None and v._embedder is not None
    collect.assert_called_once()


def test_unload_depth_only_drops_depth():
    v = _loaded_vision()
    with mock.patch.object(vision_mod.gc, "collect") as collect:
        v.unload_depth()
    assert v._depth is None
    assert v._detector is not None and v._embedder is not None
    collect.assert_called_once()


def test_unload_embedder_only_drops_embedder():
    v = _loaded_vision()
    with mock.patch.object(vision_mod.gc, "collect") as collect:
        v.unload_embedder()
    assert v._embedder is None
    assert v._detector is not None and v._depth is not None
    collect.assert_called_once()


def test_single_unload_is_noop_when_not_loaded():
    """Yüklü olmayan modeli boşaltmak gc maliyeti getirmesin (hız kaybı yok)."""
    v = Vision()
    with mock.patch.object(vision_mod.gc, "collect") as collect:
        v.unload_detector()
        v.unload_depth()
        v.unload_embedder()
    collect.assert_not_called()


def test_unload_drops_all_and_collects_garbage():
    v = _loaded_vision()
    with mock.patch.object(vision_mod.gc, "collect") as collect:
        v.unload()
    assert v._detector is None and v._depth is None and v._embedder is None
    assert v._detector_classes == ()
    collect.assert_called_once()


def test_free_cuda_empties_cache_after_gc_when_cuda_available():
    calls = []
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: calls.append("empty_cache"))
    )
    with mock.patch.dict(sys.modules, {"torch": fake_torch}), \
            mock.patch.object(vision_mod.gc, "collect", side_effect=lambda: calls.append("gc")):
        Vision().unload()
    assert calls == ["gc", "empty_cache"]


def test_free_cuda_skips_empty_cache_without_cuda():
    empty = mock.Mock()
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=empty))
    with mock.patch.dict(sys.modules, {"torch": fake_torch}):
        Vision().unload()
    empty.assert_not_called()


# --- Ollama boşaltma ---

class FakeHttp:
    def __init__(self, ps_json=None, ps_exc=None, post_exc=None):
        self.ps_json, self.ps_exc, self.post_exc = ps_json, ps_exc, post_exc
        self.gets, self.posts = [], []

    def get(self, url, timeout=None):
        self.gets.append((url, timeout))
        if self.ps_exc:
            raise self.ps_exc
        if isinstance(self.ps_json, bytes):
            return httpx.Response(200, content=self.ps_json, request=httpx.Request("GET", url))
        return httpx.Response(200, json=self.ps_json, request=httpx.Request("GET", url))

    def post(self, url, json=None, timeout=None):
        self.posts.append((url, json))
        if self.post_exc:
            raise self.post_exc
        return httpx.Response(200, json={"done": True}, request=httpx.Request("POST", url))


def test_ollama_empty_ps_sends_no_post():
    http = FakeHttp(ps_json={"models": []})
    assert unload_ollama_if_loaded(OLLAMA, http_client=http) == []
    assert http.gets == [(f"{OLLAMA}/api/ps", gpulock.OLLAMA_PS_TIMEOUT)]
    assert gpulock.OLLAMA_PS_TIMEOUT <= 3
    assert http.posts == []


def test_ollama_loaded_models_are_unloaded_with_keep_alive_zero():
    http = FakeHttp(ps_json={"models": [{"name": "qwen3:4b-instruct-2507-q4_K_M"}, {"name": "qwen3-vl:4b-instruct"}]})
    assert unload_ollama_if_loaded(OLLAMA, http_client=http) == [
        "qwen3:4b-instruct-2507-q4_K_M", "qwen3-vl:4b-instruct"
    ]
    assert http.posts == [
        (f"{OLLAMA}/api/generate", {"model": "qwen3:4b-instruct-2507-q4_K_M", "prompt": "", "keep_alive": 0}),
        (f"{OLLAMA}/api/generate", {"model": "qwen3-vl:4b-instruct", "prompt": "", "keep_alive": 0}),
    ]


@pytest.mark.parametrize("http", [
    FakeHttp(ps_exc=httpx.ConnectError("yok")),
    FakeHttp(ps_exc=httpx.ReadTimeout("yavaş")),
    FakeHttp(ps_json=b"bozuk json{"),
    FakeHttp(ps_json={"models": [{"model": "adsiz"}]}),  # "name" yok -> KeyError
])
def test_ollama_errors_do_not_crash(http):
    assert unload_ollama_if_loaded(OLLAMA, http_client=http) == []
    assert http.posts == []


def test_ollama_unload_post_failure_does_not_crash():
    http = FakeHttp(ps_json={"models": [{"name": "m"}]}, post_exc=httpx.ConnectError("koptu"))
    assert unload_ollama_if_loaded(OLLAMA, http_client=http) == []


# --- GPU kilidi ---

def _redis_with_lock(lock):
    client = mock.Mock()
    client.lock.return_value = lock
    return client


def test_gpu_lock_acquires_and_releases():
    lock = mock.Mock()
    lock.acquire.return_value = True
    client = _redis_with_lock(lock)
    with gpu_lock(timeout=60, blocking_timeout=5, client=client):
        lock.acquire.assert_called_once()
        lock.release.assert_not_called()
    client.lock.assert_called_once_with(LOCK_NAME, timeout=60, blocking_timeout=5)
    lock.release.assert_called_once()


def test_gpu_lock_released_even_if_body_raises():
    lock = mock.Mock()
    lock.acquire.return_value = True
    with pytest.raises(RuntimeError, match="patladı"):
        with gpu_lock(client=_redis_with_lock(lock)):
            raise RuntimeError("patladı")
    lock.release.assert_called_once()


def test_gpu_lock_redis_unreachable_falls_back():
    lock = mock.Mock()
    lock.acquire.side_effect = RedisConnectionError("Redis yok")
    ran = []
    with gpu_lock(client=_redis_with_lock(lock)):
        ran.append(True)
    assert ran == [True]
    lock.release.assert_not_called()


def test_gpu_lock_default_client_unreachable_falls_back(monkeypatch):
    """client verilmezse ayarlardaki Redis kullanılır; bağlanamazsa yine çökmez."""
    lock = mock.Mock()
    lock.acquire.side_effect = RedisConnectionError("Redis yok")
    from_url = mock.Mock(return_value=_redis_with_lock(lock))
    monkeypatch.setattr(gpulock.Redis, "from_url", from_url)
    with gpu_lock():
        pass
    from_url.assert_called_once()


def test_gpu_lock_timeout_continues_without_lock():
    lock = mock.Mock()
    lock.acquire.return_value = False  # blocking_timeout doldu
    with gpu_lock(client=_redis_with_lock(lock)):
        pass
    lock.release.assert_not_called()


def test_gpu_lock_expired_release_does_not_crash():
    lock = mock.Mock()
    lock.acquire.return_value = True
    lock.release.side_effect = LockNotOwnedError("süresi doldu")
    with gpu_lock(client=_redis_with_lock(lock)):
        pass


# --- embed_reference ---

@contextmanager
def _fake_session(ref):
    session = mock.Mock()
    session.get.return_value = ref
    yield session


@pytest.fixture
def fake_pipeline(monkeypatch):
    v = mock.Mock()
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "gpu_lock", lambda *a, **k: nullcontext())
    unload_ollama = mock.Mock(return_value=[])
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", unload_ollama)
    return v, unload_ollama, monkeypatch


def test_embed_reference_missing_ref_returns_safely(fake_pipeline):
    v, unload_ollama, mp = fake_pipeline
    mp.setattr(pipeline, "SessionLocal", lambda: _fake_session(None))
    pipeline.embed_reference(999)
    v.detect.assert_not_called()
    unload_ollama.assert_not_called()
    v.unload.assert_called_once()


def test_embed_reference_unloads_even_on_error(fake_pipeline):
    v, _, mp = fake_pipeline
    ref = mock.Mock(image_path="/yok/boyle/bir/dosya.jpg")
    mp.setattr(pipeline, "SessionLocal", lambda: _fake_session(ref))
    with pytest.raises(FileNotFoundError):
        pipeline.embed_reference(1)
    v.unload.assert_called_once()


def test_embed_reference_stages(fake_pipeline, tmp_path):
    v, unload_ollama, mp = fake_pipeline
    path = tmp_path / "ref.png"
    Image.new("RGB", (40, 30)).save(path)
    ref = mock.Mock(image_path=str(path))
    ref.item.detector_prompt = "thermos, bottle"
    v.detect.return_value = []
    v.embed.return_value = [[0.1, 0.2]]
    mp.setattr(pipeline, "SessionLocal", lambda: _fake_session(ref))
    pipeline.embed_reference(1)
    unload_ollama.assert_called_once()
    v.detect.assert_called_once()
    assert v.detect.call_args.args[1] == ["thermos", "bottle"]
    v.unload_detector.assert_called_once()
    assert ref.embedding == [0.1, 0.2]
    v.unload.assert_called_once()


# --- llm.answer ---

def test_llm_answer_broken_json_falls_back(monkeypatch):
    item = types.SimpleNamespace(id=1, name="termos", aliases=[])
    session = mock.Mock()
    session.scalars.return_value.all.return_value = [item]
    monkeypatch.setattr(llm, "fact_sheet", lambda s, i: "termos: masanın üstünde")
    monkeypatch.setattr(llm, "gpu_lock", lambda *a, **k: nullcontext())

    def broken_post(url, **kw):
        return httpx.Response(200, content=b"<html>bozuk", request=httpx.Request("POST", url))

    monkeypatch.setattr(llm.httpx, "post", broken_post)
    out = llm.answer(session, "Termosum nerede?")
    assert out["items"] == [1]
    assert "LLM'e ulaşılamadı" in out["answer"]
    assert "termos: masanın üstünde" in out["answer"]


def test_llm_answer_holds_gpu_lock_without_keep_alive(monkeypatch):
    item = types.SimpleNamespace(id=1, name="termos", aliases=[])
    session = mock.Mock()
    session.scalars.return_value.all.return_value = [item]
    monkeypatch.setattr(llm, "fact_sheet", lambda s, i: "olgu")
    events = []

    @contextmanager
    def fake_lock(*a, **k):
        events.append("al")
        yield
        events.append("bırak")

    def post(url, json=None, **kw):
        events.append("post")
        assert "keep_alive" not in json
        return httpx.Response(200, json={"message": {"content": "Termosun masada."}}, request=httpx.Request("POST", url))

    monkeypatch.setattr(llm, "gpu_lock", fake_lock)
    monkeypatch.setattr(llm.httpx, "post", post)
    assert llm.answer(session, "Termosum nerede?")["answer"] == "Termosun masada."
    assert events == ["al", "post", "bırak"]


# --- vlm ---

def test_vlm_mark_clips_box_to_image_edges():
    img = Image.new("RGB", (100, 80))
    marked = np.asarray(vlm.mark(img, Box(50, 40, 150, 120)))
    red = (marked[..., 0] == 255) & (marked[..., 1] == 0)
    assert red[60, 99]  # sağ kenar görüntünün son sütununa kırpıldı
    assert red[79, 75]  # alt kenar görüntünün son satırına kırpıldı
    assert not red[:30].any()  # kutunun üstü boş


def test_vlm_mark_box_fully_outside_does_not_crash():
    vlm.mark(Image.new("RGB", (50, 50)), Box(-30, -30, -10, -10))


@pytest.mark.parametrize("text,expected", [
    ("<think>kutuya bakayım, masada duruyor</think>\nYes.", True),
    ("<think>hmm</think> no", False),
    ("<think>bilmiyorum</think>", None),
    ("Yes.", True),
])
def test_vlm_parse_answer_strips_thinking(text, expected):
    assert vlm.parse_answer(text) is expected


def test_vlm_ask_once_broken_json_returns_none(monkeypatch):
    def broken_post(url, **kw):
        return httpx.Response(200, content=b"bozuk", request=httpx.Request("POST", url))

    monkeypatch.setattr(vlm.httpx, "post", broken_post)
    assert vlm._ask_once(Image.new("RGB", (20, 20)), Box(2, 2, 10, 10), "cup", "desk") is None

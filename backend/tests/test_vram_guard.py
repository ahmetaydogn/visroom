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
from app.config import get_settings
from app.gpulock import LOCK_NAME, gpu_lock, unload_ollama_if_loaded
from app.models import EMBED_DIM, Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting
from app.spatial import Box
from app.worker import pipeline, vision as vision_mod, vlm
from app.worker.vision import Detection, Vision, resize_for_inference, scale_box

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


# --- YOLOE metin gömmesi önbelleği (O11) ---

class _EmptyBoxes:
    xyxy = conf = types.SimpleNamespace(tolist=lambda: [])
    cls = types.SimpleNamespace(int=lambda: types.SimpleNamespace(tolist=lambda: []))

    def __len__(self):
        return 0


class _FakeYOLOE:
    """get_text_pe + set_classes(classes, embeddings) API'li sahte YOLOE; tespit döndürmez."""

    def __init__(self):
        self.pe_calls: list[tuple[str, ...]] = []
        self.set_calls: list[tuple[tuple[str, ...], object]] = []

    def get_text_pe(self, classes):
        self.pe_calls.append(tuple(classes))
        return ("pe", tuple(classes))

    def set_classes(self, classes, embeddings=None):
        self.set_calls.append((tuple(classes), embeddings))

    def predict(self, image, **kwargs):
        return [types.SimpleNamespace(boxes=_EmptyBoxes(), masks=None, names={})]


@pytest.fixture
def fake_ultralytics(monkeypatch):
    """detect() içindeki `from ultralytics import YOLOE` gerçek kütüphaneyi (GPU, ağırlık) yüklemesin."""
    mod = types.ModuleType("ultralytics")
    mod.YOLOE = mock.Mock(side_effect=AssertionError("dedektör önceden kurulu olmalı"))
    monkeypatch.setitem(sys.modules, "ultralytics", mod)


def test_detect_imgsz_override_is_per_call(fake_ultralytics):
    v = Vision()
    v._detector = det = _FakeYOLOE()
    image = Image.new("RGB", (32, 32))
    with mock.patch.object(det, "predict", wraps=det.predict) as predict:
        v.detect(image, ["bookshelf"])
        v.detect(image, ["bookshelf"], imgsz=640)
        v.detect(image, ["bookshelf"])
    assert [c.kwargs["imgsz"] for c in predict.call_args_list] == [v.s.detect_imgsz, 640, v.s.detect_imgsz]


def test_detect_caches_text_embeddings_per_class_list(fake_ultralytics):
    """Eşya ve destek istemleri arasında gidip gelince her liste yalnızca bir kez kodlanır."""
    v = Vision()
    v._detector = det = _FakeYOLOE()
    img = Image.new("RGB", (32, 32))
    for _ in range(3):  # 3 fotoğraf: eşya geçişi + destek geçişi
        v.detect(img, ["phone", "cup", "cup"])
        v.detect(img, ["book"])
    assert det.pe_calls == [("cup", "phone"), ("book",)]
    assert len(det.set_calls) == 6
    # Önbellekten gelen gömme doğru sınıf listesiyle eşleşiyor.
    assert all(emb == ("pe", classes) for classes, emb in det.set_calls)


def test_detect_same_classes_does_not_reset(fake_ultralytics):
    v = Vision()
    v._detector = det = _FakeYOLOE()
    img = Image.new("RGB", (32, 32))
    v.detect(img, ["cup"])
    v.detect(img, ["cup"])
    assert det.pe_calls == [("cup",)] and len(det.set_calls) == 1


@pytest.mark.parametrize("unload", ["unload_detector", "unload"])
def test_unload_clears_text_embedding_cache(fake_ultralytics, unload):
    """Önbellekteki gömmeler GPU tensörü: dedektörle birlikte bırakılmalı, yeni dedektörde yeniden hesaplanmalı."""
    v = Vision()
    v._detector = _FakeYOLOE()
    img = Image.new("RGB", (32, 32))
    v.detect(img, ["cup"])
    assert v._text_pe_cache
    with mock.patch.object(vision_mod.gc, "collect"):
        getattr(v, unload)()
    assert v._text_pe_cache == {}
    v._detector = det2 = _FakeYOLOE()
    v.detect(img, ["cup"])
    assert det2.pe_calls == [("cup",)]


def test_detect_falls_back_without_get_text_pe(fake_ultralytics):
    """get_text_pe olmayan dedektör (eski sürüm/sahte nesne): set_classes(list) eski yolu."""
    calls = []
    det = types.SimpleNamespace(
        set_classes=lambda *a: calls.append(a),
        predict=lambda image, **kw: [types.SimpleNamespace(boxes=_EmptyBoxes(), masks=None, names={})],
    )
    v = Vision()
    v._detector = det
    v.detect(Image.new("RGB", (32, 32)), ["cup", "book"])
    assert calls == [(["book", "cup"],)]
    assert v._text_pe_cache == {}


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
    """Boşaltma isteği başarılı olan model `/api/ps` listesinden düşer."""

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
        self.ps_json = {"models": [m for m in self.ps_json["models"] if m["name"] != json["model"]]}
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
    # Jeton iş parçacığına özel kalırsa yenileme iş parçacığı kilidi uzatamaz.
    client.lock.assert_called_once_with(LOCK_NAME, timeout=60, blocking_timeout=5, thread_local=False)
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


# --- embed_reference ve embed_references ---

def _save_reference(session, image_path: str, prompt: str = "thermos") -> ItemReference:
    ref = ItemReference(item=Item(name=f"eşya-{prompt}", detector_prompt=prompt), image_path=image_path)
    session.add(ref)
    session.commit()
    return ref


@pytest.fixture
def fake_pipeline(monkeypatch):
    v = mock.Mock()
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "gpu_lock", lambda *a, **k: nullcontext())
    unload_ollama = mock.Mock(return_value=[])
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", unload_ollama)
    return v, unload_ollama, monkeypatch


def test_embed_reference_missing_ref_returns_safely(fake_pipeline, db_session, caplog):
    v, unload_ollama, mp = fake_pipeline
    mp.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    pipeline.embed_reference(999)
    assert "referans 999 bulunamadı" in caplog.text
    v.detect.assert_not_called()
    v.embed.assert_not_called()
    unload_ollama.assert_not_called()
    v.unload.assert_called_once()


def test_embed_reference_unloads_even_on_error(fake_pipeline, db_session):
    v, _, mp = fake_pipeline
    ref = _save_reference(db_session, "/yok/boyle/bir/dosya.jpg")
    mp.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    with pytest.raises(RuntimeError):
        pipeline.embed_reference(ref.id)
    v.unload.assert_called_once()


@pytest.mark.parametrize("imgsz, sizes", [(512, [512]), (1280, [640, 1280])])
def test_embed_reference_stages(fake_pipeline, db_session, tmp_path, imgsz, sizes):
    v, unload_ollama, mp = fake_pipeline
    mp.setattr(get_settings(), "detect_imgsz", imgsz)
    path = tmp_path / "ref.png"
    Image.new("RGB", (40, 30)).save(path)
    ref = _save_reference(db_session, str(path), "thermos, bottle")
    vector = [0.5] + [0.0] * (EMBED_DIM - 1)
    v.detect.return_value = []
    v.embed.return_value = [vector]
    mp.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    pipeline.embed_reference(ref.id)
    unload_ollama.assert_called_once()
    assert [call.kwargs["imgsz"] for call in v.detect.call_args_list] == sizes
    assert all(call.args[1] == ["thermos", "bottle"] for call in v.detect.call_args_list)
    v.unload_detector.assert_called_once()
    assert v.embed.call_args.args[0][0].size == (40, 30)
    db_session.expire_all()
    saved = db_session.get(ItemReference, ref.id)
    assert saved.bbox == [0, 0, 40, 30]
    assert list(saved.embedding) == vector
    v.unload.assert_called_once()


def _install_stage_tracked_vision(monkeypatch):
    """Gerçek Vision üzerinde dedektör ve gömme modelinin yüklenme, çağrı ve bellek çakışmasını izle."""
    events: list[str] = []
    detectors: list[_FakeYOLOE] = []
    v = Vision()
    v.s.detect_imgsz = 640

    def load_detector(_weights):
        assert v._embedder is None, "dedektör yüklenirken gömme modeli bellekte kalmış"
        events.append("load_detector")
        det = _FakeYOLOE()
        orig_predict = det.predict

        def predict(image, **kwargs):
            assert v._embedder is None
            events.append("detect")
            return orig_predict(image, **kwargs)

        det.predict = predict
        detectors.append(det)
        return det

    torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False, empty_cache=lambda: None),
        inference_mode=nullcontext,
        nn=types.SimpleNamespace(functional=types.SimpleNamespace(
            normalize=lambda feats, dim: types.SimpleNamespace(cpu=lambda: feats),
        )),
    )

    def load_pretrained(component, _name):
        assert v._detector is None, "gömme modeli yüklenirken dedektör bellekte kalmış"
        if component == "proc":
            events.append("load_embedder")
            return lambda *, images, return_tensors: types.SimpleNamespace(to=lambda _d: {"n": len(images)})
        return types.SimpleNamespace(to=lambda _d: types.SimpleNamespace(
            eval=lambda: (lambda **kw: (
                events.append(f"embed:{kw['n']}"),
                types.SimpleNamespace(pooler_output=np.tile([1.0] + [0.0] * (EMBED_DIM - 1), (kw["n"], 1))),
            )[1]),
        ))

    transformers = types.SimpleNamespace(AutoImageProcessor="proc", AutoModel="model")
    monkeypatch.setattr(vision_mod, "_load_detector", load_detector)
    monkeypatch.setattr(vision_mod, "_load_pretrained", load_pretrained)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(pipeline, "_vision", v)
    return v, events, detectors


def test_embed_references_three_items_loads_each_model_once_and_groups_prompts(db_session, tmp_path, monkeypatch):
    v, events, detectors = _install_stage_tracked_vision(monkeypatch)
    locks = []

    @contextmanager
    def lock():
        locks.append("lock")
        yield

    unload_ollama = mock.Mock(return_value=[])
    monkeypatch.setattr(pipeline, "gpu_lock", lock)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", unload_ollama)
    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))

    refs = []
    for idx, prompt in enumerate(("thermos, bottle", "wallet", "bottle, thermos")):
        path = tmp_path / f"r{idx}.png"
        Image.new("RGB", (40 + idx * 10, 30)).save(path)
        refs.append(_save_reference(db_session, str(path), prompt))

    pipeline.embed_references([r.id for r in refs])

    assert locks == ["lock"]
    unload_ollama.assert_called_once()
    assert events == ["load_detector", "detect", "detect", "detect", "load_embedder", "embed:1", "embed:1", "embed:1"]
    assert len(detectors) == 1
    # 1. ve 3. referans aynı istem kümesini paylaştığı için arka arkaya tespit edilir; set_classes 3 değil 2 kez çalışır.
    assert [classes for classes, _ in detectors[0].set_calls] == [("bottle", "thermos"), ("wallet",)]
    assert v._detector is None and v._embedder is None
    db_session.expire_all()
    assert all(db_session.get(ItemReference, r.id).embedding is not None for r in refs)
    assert [db_session.get(ItemReference, r.id).bbox for r in refs] == [
        [0, 0, 40, 30], [0, 0, 50, 30], [0, 0, 60, 30],
    ]


def test_embed_references_seventeen_items_runs_in_two_batches(db_session, tmp_path, monkeypatch):
    v, events, _ = _install_stage_tracked_vision(monkeypatch)
    monkeypatch.setattr(pipeline, "gpu_lock", nullcontext)
    unload_ollama = mock.Mock(return_value=[])
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", unload_ollama)
    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    commits = mock.Mock(wraps=db_session.commit)

    refs = []
    for idx in range(17):
        path = tmp_path / f"r{idx}.png"
        Image.new("RGB", (32, 24)).save(path)
        refs.append(_save_reference(db_session, str(path), "thermos"))
    monkeypatch.setattr(db_session, "commit", commits)

    pipeline.embed_references([r.id for r in refs])

    unload_ollama.assert_called_once()
    assert events == [
        "load_detector", *(["detect"] * 16),
        "load_embedder", *(["embed:1"] * 16),
        "load_detector", "detect",
        "load_embedder", "embed:1",
    ]
    assert commits.call_count == 17
    assert v._detector is None and v._embedder is None
    db_session.expire_all()
    assert all(db_session.get(ItemReference, r.id).bbox == [0, 0, 32, 24] for r in refs)
    assert all(db_session.get(ItemReference, r.id).embedding is not None for r in refs)


# --- llm.answer ---

def test_llm_answer_broken_json_falls_back(monkeypatch, ollama_post):
    item = types.SimpleNamespace(id=1, name="termos", aliases=[])
    session = mock.Mock()
    session.scalars.return_value.all.side_effect = [[item], []]  # eşya ve oda katalogları
    monkeypatch.setattr(llm, "last_seen", lambda s, i: None)
    monkeypatch.setattr(llm, "fact_sheet", mock.Mock(return_value="termos: masanın üstünde"))
    monkeypatch.setattr(llm, "gpu_lock", lambda *a, **k: nullcontext())

    def broken_post(url, **kw):
        return httpx.Response(200, content=b"<html>bozuk", request=httpx.Request("POST", url))

    ollama_post.side_effect = broken_post
    out = llm.answer(session, "Termosum nerede?")
    assert out["items"] == [1]
    assert "LLM'e ulaşılamadı" in out["answer"]
    assert "termos: masanın üstünde" in out["answer"]


def test_llm_answer_holds_gpu_lock_without_keep_alive(monkeypatch, ollama_post):
    item = types.SimpleNamespace(id=1, name="termos", aliases=[])
    session = mock.Mock()
    session.scalars.return_value.all.side_effect = [[item], []]  # eşya ve oda katalogları
    monkeypatch.setattr(llm, "last_seen", lambda s, i: None)
    monkeypatch.setattr(llm, "fact_sheet", mock.Mock(return_value="olgu"))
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
    ollama_post.side_effect = post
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


def test_vlm_ask_once_broken_json_returns_none(ollama_post):
    def broken_post(url, **kw):
        return httpx.Response(200, content=b"bozuk", request=httpx.Request("POST", url))

    ollama_post.side_effect = broken_post
    assert vlm._ask_once(Image.new("RGB", (20, 20)), Box(2, 2, 10, 10), "cup", "desk") is None


# --- Görev 1.6 (Y6): yüksek çözünürlüklü fotoğrafı çıkarımdan önce küçültme ---

@pytest.mark.parametrize("size", [(1600, 1200), (1200, 1600), (1000, 750), (1600, 1600)])
def test_resize_for_inference_small_image_is_untouched(size):
    img = Image.new("RGB", size)
    out, scale = resize_for_inference(img, 1600)
    assert out is img and scale == 1.0  # yeniden örnekleme yok: piksel düzeyinde aynı nesne


@pytest.mark.parametrize("size,expected", [((8000, 6000), (1600, 1200)), ((6000, 8000), (1200, 1600))])
def test_resize_for_inference_48mp_keeps_aspect(size, expected):
    out, scale = resize_for_inference(Image.new("RGB", size), 1600)
    assert out.size == expected
    assert scale == pytest.approx(0.2)


def test_resize_for_inference_odd_size_rounds():
    out, scale = resize_for_inference(Image.new("RGB", (6000, 4000)), 1600)
    assert out.size == (1600, 1067) and scale == pytest.approx(1600 / 6000)


@pytest.mark.parametrize("max_side", [0, -1])
def test_resize_for_inference_disabled(max_side):
    img = Image.new("RGB", (8000, 6000))
    out, scale = resize_for_inference(img, max_side)
    assert out is img and scale == 1.0


def test_scale_box_identity_keeps_mask():
    mask = np.ones((4, 4), bool)
    box = Box(1, 2, 3, 4, mask=mask, support=mask)
    assert scale_box(box, 1.0) is box


def test_scale_box_back_to_original_drops_mask():
    box = Box(100, 50, 300, 250, depth=0.4, mask=np.ones((4, 4), bool), support=np.ones((4, 4), bool))
    out = scale_box(box, 1.0 / 0.2)
    assert (out.x1, out.y1, out.x2, out.y2) == pytest.approx((500, 250, 1500, 1250))
    assert out.mask is None and out.support is None
    assert out.depth == 0.4
    assert (box.x1, box.mask is not None) == (100, True)  # asıl kutu değişmedi


def test_embed_reference_crops_original_resolution(fake_pipeline, db_session, tmp_path):
    """Tespit küçültülmüş görüntüde, DINOv2 kırpması orijinal çözünürlükten."""
    v, _, mp = fake_pipeline
    path = tmp_path / "ref.png"
    Image.new("RGB", (400, 200)).save(path)
    ref = _save_reference(db_session, str(path), "thermos")
    vector = [0.25] + [0.0] * (EMBED_DIM - 1)
    mp.setattr(get_settings(), "max_image_side", 100)  # 400x200 -> 100x50, ölçek 0.25
    v.detect.return_value = [Detection("thermos", Box(10, 10, 30, 40), 0.9)]
    v.embed.return_value = [vector]
    mp.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    pipeline.embed_reference(ref.id)
    assert v.detect.call_args.args[0].size == (100, 50)
    assert v.embed.call_args.args[0][0].size == (80, 120)  # (30-10)*4 x (40-10)*4
    db_session.expire_all()
    saved = db_session.get(ItemReference, ref.id)
    assert saved.bbox == [40, 40, 120, 160]
    assert list(saved.embedding) == vector


def test_process_saves_bbox_in_original_coordinates(db_session, tmp_path, monkeypatch):
    """Büyük fotoğraf: geometri küçültülmüş görüntüde, Sighting.bbox orijinal koordinatta."""
    img_path = tmp_path / "buyuk.png"
    Image.new("RGB", (400, 200)).save(img_path)
    monkeypatch.setattr(get_settings(), "max_image_side", 100)  # ölçek 0.25
    room = Room(name="oda")
    db_session.add(room)
    db_session.flush()
    desk = Anchor(room_id=room.id, name="masa", detector_prompt="desk")
    phone = Item(name="telefon", detector_prompt="phone", aliases=[])
    db_session.add_all([desk, phone])
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path=str(img_path))
    db_session.add(obs)
    db_session.commit()

    seen_sizes = []

    def detect(image, prompts, *, imgsz=None):
        if imgsz is not None:
            assert imgsz == 640 and prompts == ["carpet", "desk", "rug"]
        seen_sizes.append(image.size)
        table = {"desk": (Box(0, 25, 100, 50), 0.9), "phone": (Box(10, 15, 30, 27), 0.8)}  # 100x50 koordinatı
        return [Detection(p, *table[p]) for p in prompts if p in table]

    v = mock.Mock()
    v.detect.side_effect = detect
    v.depth_map.return_value = None
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", mock.Mock(return_value=[]))
    monkeypatch.setattr(pipeline, "ask_on", mock.Mock(side_effect=AssertionError("VLM'e sorulmamalı")))
    pipeline._process(db_session, obs)
    db_session.commit()

    assert set(seen_sizes) == {(100, 50)}
    assert v.depth_map.call_args.args[0].size == (100, 50)
    sg = db_session.query(Sighting).filter(Sighting.observation_id == obs.id).one()
    assert (sg.item_id, sg.anchor_id, sg.relation) == (phone.id, desk.id, Relation.on)
    assert sg.bbox == pytest.approx([40, 60, 120, 108])


def test_process_distractors(db_session, tmp_path, monkeypatch):
    """Çeldiriciler (Y7): ana tespit geçişine girer; eşya olarak kaydedilmez, destek zincirine girmez.
    Kullanıcı "lamp"ı eşya olarak kaydettiyse o istem çeldirici sayılmaz ve eşyanın tespiti bastırılmaz."""
    img_path = tmp_path / "masa.png"
    Image.new("RGB", (400, 200)).save(img_path)
    monkeypatch.setattr(get_settings(), "max_image_side", 1600)
    monkeypatch.setattr(get_settings(), "distractor_prompts", ["computer monitor", "monitor", "desk lamp", "lamp"])
    room = Room(name="oda")
    db_session.add(room)
    db_session.flush()
    desk = Anchor(room_id=room.id, name="masa", detector_prompt="desk")
    phone = Item(name="telefon", detector_prompt="phone", aliases=[])
    lamp = Item(name="lambam", detector_prompt="lamp", aliases=[])
    db_session.add_all([desk, phone, lamp])
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path=str(img_path))
    db_session.add(obs)
    db_session.commit()

    desk_mask = np.zeros((200, 400), dtype=bool)
    desk_mask[100:200, :] = True
    table = {
        "desk": (Box(0, 100, 400, 200, mask=desk_mask), 0.9),
        "phone": (Box(40, 60, 120, 108), 0.8),
        "lamp": (Box(300, 40, 340, 105), 0.7),           # kullanıcının lambası
        "monitor": (Box(150, 0, 260, 95), 0.9),          # çeldirici
        "desk lamp": (Box(200, 30, 230, 104), 0.95),     # çeldirici (lambadan daha güvenli)
    }
    calls = []

    def detect(image, prompts, *, imgsz=None):
        if imgsz is not None:
            assert imgsz == 640 and prompts == ["carpet", "desk", "rug"]
        calls.append(list(prompts))
        return [Detection(p, *table[p]) for p in prompts if p in table]

    chain_others = []

    def spy_chain(anchor, others, depth=None):
        chain_others.extend((b.x1, b.y1, b.x2, b.y2) for b in others)
        return anchor.mask

    v = mock.Mock()
    v.detect.side_effect = detect
    v.depth_map.return_value = None
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "support_chain", spy_chain)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", mock.Mock(return_value=[]))
    monkeypatch.setattr(pipeline, "ask_on", mock.Mock(side_effect=AssertionError("VLM'e sorulmamalı")))
    pipeline._process(db_session, obs)
    db_session.commit()

    # Çeldiriciler ana geçişte; "lamp" kullanıcı istemi olarak bir kez; destek geçişinde çeldirici yok.
    assert calls[0] == sorted({"desk", "phone", "lamp", "computer monitor", "monitor", "desk lamp"})
    assert calls[2:] == [["carpet", "desk", "rug"]]
    assert all(p not in {"computer monitor", "monitor", "desk lamp"} for c in calls[1:] for p in c)
    # Destek zinciri: eşyalar var, çeldiriciler yok.
    assert (40, 60, 120, 108) in chain_others and (300, 40, 340, 105) in chain_others
    assert (150, 0, 260, 95) not in chain_others and (200, 30, 230, 104) not in chain_others
    # Kayıtlar: yalnızca kayıtlı eşyalar; lamba kendi tespitiyle (daha güvenli "desk lamp" değil).
    sgs = {sg.item_id: sg for sg in db_session.query(Sighting).filter(Sighting.observation_id == obs.id)}
    assert set(sgs) == {phone.id, lamp.id}
    assert sgs[lamp.id].bbox == [300, 40, 340, 105]
    assert all(sg.bbox not in ([150, 0, 260, 95], [200, 30, 230, 104]) for sg in sgs.values())


def test_process_small_image_bbox_unchanged(db_session, tmp_path, monkeypatch):
    """Sınırın altındaki fotoğraf: görüntü ve bbox birebir aynı (ölçek 1.0)."""
    img_path = tmp_path / "kucuk.png"
    Image.new("RGB", (400, 200)).save(img_path)
    monkeypatch.setattr(get_settings(), "max_image_side", 1600)
    room = Room(name="oda")
    db_session.add(room)
    db_session.flush()
    desk = Anchor(room_id=room.id, name="masa", detector_prompt="desk")
    phone = Item(name="telefon", detector_prompt="phone", aliases=[])
    db_session.add_all([desk, phone])
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path=str(img_path))
    db_session.add(obs)
    db_session.commit()

    def detect(image, prompts, *, imgsz=None):
        if imgsz is not None:
            assert imgsz == 640 and prompts == ["carpet", "desk", "rug"]
        assert image.size == (400, 200)
        table = {"desk": (Box(0, 100, 400, 200), 0.9), "phone": (Box(40, 60, 120, 108), 0.8)}
        return [Detection(p, *table[p]) for p in prompts if p in table]

    v = mock.Mock()
    v.detect.side_effect = detect
    v.depth_map.return_value = None
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", mock.Mock(return_value=[]))
    monkeypatch.setattr(pipeline, "ask_on", mock.Mock(side_effect=AssertionError("VLM'e sorulmamalı")))
    pipeline._process(db_session, obs)
    db_session.commit()
    sg = db_session.query(Sighting).filter(Sighting.observation_id == obs.id).one()
    assert sg.bbox == [40, 60, 120, 108]

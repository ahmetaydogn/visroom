"""Bulutsuz eşya araması, ikiz mobilya ve buluta ulaşılamayınca yerele geçiş. Gerçek model veya ağ kullanılmaz."""

import json
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from PIL import Image

from app import cloud_ai, ui_reads
from app.config import Settings, get_settings
from app.models import (
    EMBED_DIM, Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting, utcnow,
)
from app.schemas import ObservationOut
from app.spatial import Box
from app.worker import pipeline, twins, vlm
from app.worker.vision import Detection, JobTimeoutException

MODEL = "qwen3-vl:8b-instruct"
FOUND = '{"found": true, "confidence": 90, "box": [250, 250, 750, 750]}'
MISSING = '{"found": false, "confidence": 0, "box": null}'
SAME = '{"differences": "none", "same": true}'


@pytest.fixture
def local(ollama_post, monkeypatch):
    s = get_settings()
    s.vlm_provider, s.vlm_model, s.vlm_reference_search_enabled = "ollama", MODEL, True
    monkeypatch.setattr(httpx, "post", Mock(side_effect=AssertionError("buluta istek gitti")))

    def replies(*texts):
        ollama_post.return_value.json.side_effect = [
            {"message": {"content": text}, "prompt_eval_count": 50, "eval_count": 5} for text in texts]

    return SimpleNamespace(s=s, post=ollama_post, replies=replies)


def test_reference_search_asks_local_model_part_by_part(local):
    local.replies(FOUND, SAME)
    refs = [Image.new("RGB", (100, 60)) for _ in range(6)]
    usage = cloud_ai.TokenUsage()
    assert vlm.find_reference(Image.new("RGB", (400, 200)), "mug", refs, usage=usage) == Box(100, 50, 300, 150)
    assert (usage.prompt, usage.completion) == (100, 10)
    for call, prompt in zip(local.post.call_args_list, ("Is this SAME individual mug", "Decide whether the CANDIDATE"), strict=True):
        assert call.args == (local.s.ollama_url + "/api/chat",)
        body = call.kwargs["json"]
        assert (body["model"], body["think"], body["stream"]) == (MODEL, False, False)
        assert body["options"] == {"temperature": 0, "num_predict": 1024, "num_ctx": 8192}
        # Giriş, üç referans, başlık, oda veya aday, soru. Sıra korunur.
        assert [len(m.get("images", [])) for m in body["messages"]] == [0, 1, 1, 1, 0, 1, 0]
        assert body["messages"][-1]["content"].startswith(prompt)
        assert all(m["role"] == "user" for m in body["messages"])


@pytest.mark.parametrize("text", ["bozuk", ""])
def test_local_model_is_not_asked_twice_after_invalid_answer(local, text):
    local.replies(text)
    with pytest.raises(vlm.ReferenceSearchError):
        vlm.find_reference(Image.new("RGB", (400, 200)), "mug", [Image.new("RGB", (50, 50))])
    local.post.assert_called_once()


def test_bare_false_from_local_model_means_not_found(local):
    local.replies("false\n")
    assert vlm.find_reference(Image.new("RGB", (400, 200)), "mug", [Image.new("RGB", (50, 50))]) is None
    local.post.assert_called_once()


def test_location_question_keeps_scan_context_and_default_stays_unchanged(local):
    ask = lambda: vlm.ask_on(Image.new("RGB", (100, 100)), Box(10, 10, 40, 40), "mug", "desk")  # noqa: E731
    local.replies("yes", "yes", "yes")
    for reference, twin, expected in ((True, False, True), (False, True, True), (False, False, False)):
        local.s.vlm_reference_search_enabled, local.s.twin_anchors_enabled = reference, twin
        assert ask() is True
        assert ("num_ctx" in local.post.call_args.kwargs["json"]["options"]) is expected


@pytest.fixture
def beds(tmp_path, local):
    (tmp_path / "anchors").mkdir()
    local.s.media_dir, local.s.twin_anchors_enabled = str(tmp_path), True
    pair = []
    for i in (4, 7):
        path = tmp_path / "anchors" / f"{i}.jpg"
        Image.new("RGB", (400, 200)).save(path)
        pair.append(Anchor(id=i, name=str(i), detector_prompt="bed", image_path=str(path), bbox=[10, 10, 200, 150]))
    frame = (Image.new("RGB", (200, 200)), [Detection("bed", Box(0, 40, 80, 100), .9), Detection("bed", Box(110, 40, 190, 100), .8)])
    return lambda: twins.resolve_twins([frame], {"bed": pair}, local.s)


def test_local_twins_ask_each_box_twice_with_swapped_references(local, beds):
    local.replies(*(json.dumps({"choice": c}) for c in "ABBA"))
    assert beds() == [{0: 4, 1: 7}]
    first, second, *_ = [c.kwargs["json"]["messages"] for c in local.post.call_args_list]
    assert [len(m.get("images", [])) for m in first] == [0, 1, 0, 1, 0, 1, 0]
    assert (first[1], first[3], first[5]) == (second[3], second[1], second[5])


@pytest.mark.parametrize("answers, expected", [
    ("AAAA", {}),            # sıra değişince cevap da değişmeliydi
    ("ABAB", {}),            # ayrı duran iki kutu aynı yatak olamaz
    (["A", "B", "unsure"], {0: 4}),  # kararsız kutunun ikinci sorusu sorulmaz
])
def test_unclear_local_twins_stay_unassigned(local, beds, answers, expected):
    local.replies(*(json.dumps({"choice": c}) for c in answers))
    assert beds() == [expected]
    assert local.post.call_count == len(answers)


def test_local_twins_leave_gpu_before_depth(monkeypatch):
    unload = Mock()
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", unload)
    monkeypatch.setattr(pipeline, "resolve_twins", Mock(return_value=[]))
    s = get_settings()
    pipeline._resolve_twins([], SimpleNamespace(anchors_by_prompt={"bed": [1, 2]}), s)
    unload.assert_called_once_with(s.ollama_url)
    s.vlm_provider = "openai_compat"
    pipeline._resolve_twins([], SimpleNamespace(anchors_by_prompt={"bed": [1, 2]}), s)
    unload.assert_called_once()


def _search(monkeypatch, s, answers, scores=(9, 5)):
    """Üç eşyayı iki karede ara, (eşya, kare) sırasını döndür."""
    asked = []

    def find(image, name, refs):
        asked.append((name, image.getpixel((0, 0))[0]))
        answer = answers.get(asked[-1])
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(pipeline, "find_reference", find)
    monkeypatch.setattr(pipeline, "_reference_crops", lambda item, directory: ["kesit"])
    monkeypatch.setattr(pipeline, "with_depth", lambda box, depth: box)
    monkeypatch.setattr(pipeline, "_locate", lambda item_id, *a, **k: SimpleNamespace(item_id=item_id, detail={}, bbox=None))
    frames = [pipeline._Frame.prepare(Image.new("RGB", (100, 100), (score, 0, 0)), 200) for score in scores]
    for frame in frames:
        frame.anchor_boxes = {1: Box(0, 60, 100, 100)}
    items = [SimpleNamespace(id=i, detector_prompt=name) for i, name in enumerate(("mug", "watch", "bag"), 1)]
    catalog = SimpleNamespace(reference_items=items, anchor_by_id={}, seen_at=None)
    with vlm.vlm_budget(s.vlm_budget_seconds):
        pipeline._find_references(frames, SimpleNamespace(id=1), catalog, s, lambda f: f.image.getpixel((0, 0))[0])
    return asked, [sg.item_id for frame in frames for sg in frame.sightings]


def test_local_search_tries_every_item_before_next_frame(local, monkeypatch):
    box = Box(10, 10, 30, 30)
    asked, found = _search(monkeypatch, local.s, {("mug", 9): vlm.ReferenceSearchError("bozuk"), ("watch", 9): box, ("mug", 5): box})
    assert asked == [("mug", 9), ("watch", 9), ("bag", 9), ("mug", 5), ("bag", 5)]
    assert found == [2, 1]


def test_local_search_leaves_time_for_location_questions(local, monkeypatch):
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(vlm, "time", SimpleNamespace(monotonic=lambda: clock.now))
    local.s.vlm_budget_seconds, seen = 100, []

    def find(image, name, refs):
        seen.append(vlm._budget.get().deadline)
        clock.now += 30
        return None

    monkeypatch.setattr(pipeline, "vlm_budget", vlm.vlm_budget)
    asked, _ = _search(monkeypatch, local.s, {})
    assert len(asked) == 6  # süre dolmadan bütün eşyalar iki karede de aranır
    frames = [pipeline._Frame.prepare(Image.new("RGB", (100, 100)), 200)]
    frames[0].anchor_boxes = {1: Box(0, 60, 100, 100)}
    monkeypatch.setattr(pipeline, "find_reference", find)
    items = [SimpleNamespace(id=i, detector_prompt="mug") for i in range(5)]
    with vlm.vlm_budget(100):
        pipeline._find_references(frames, SimpleNamespace(id=1), SimpleNamespace(reference_items=items), local.s)
        assert seen == [70, 70, 70] and not vlm.vlm_budget_exhausted()


# --------------------------------------------------------------------------- kendiliğinden geçiş

@pytest.fixture
def cloud(monkeypatch):
    s = get_settings()
    s.vlm_provider, s.cloud_api_key, s.vlm_local_fallback_enabled = "openai_compat", "gizli-anahtar", True
    post, sleep = Mock(), Mock()
    monkeypatch.setattr(httpx, "post", post)
    monkeypatch.setattr(cloud_ai.time, "sleep", sleep)
    return SimpleNamespace(s=s, post=post, sleep=sleep)


def _reply(status=200, body=None):
    body = {"choices": [{"message": {"content": "ok"}}]} if body is None else body
    return httpx.Response(status, request=httpx.Request("POST", "https://example.org"), json=body)


def test_probe_sends_no_user_data_and_returns_after_first_success(cloud):
    cloud.post.return_value = _reply()
    assert cloud_ai.vision_available(cloud.s)
    body = cloud.post.call_args.kwargs["json"]
    assert body["messages"] == [{"role": "user", "content": "Reply with exactly one word: ok"}] and body["max_tokens"] == 16
    assert cloud.post.call_args.kwargs["timeout"] == cloud_ai.PROBE_TIMEOUT
    cloud.post.assert_called_once()
    cloud.sleep.assert_not_called()


@pytest.mark.parametrize("failure", [
    httpx.ConnectError("gizli-anahtar"), httpx.ReadTimeout("süre"), _reply(401), _reply(402), _reply(403), _reply(503),
    _reply(200, {"giriş": "sayfası"}),
])
def test_short_outage_is_retried_and_lasting_one_reported(cloud, caplog, failure):
    cloud.post.side_effect = [failure, _reply()]
    assert cloud_ai.vision_available(cloud.s)
    cloud.sleep.assert_called_once_with(cloud_ai.PROBE_PAUSE)
    cloud.post.side_effect = [failure, failure]
    assert not cloud_ai.vision_available(cloud.s)
    assert "gizli-anahtar" not in caplog.text


@pytest.fixture
def observation(db_session, monkeypatch):
    room = Room(name="Oda")
    db_session.add(room)
    db_session.flush()
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path="oda.jpg")
    db_session.add(obs)
    db_session.commit()
    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    monkeypatch.setattr(pipeline, "_vision", Mock())
    monkeypatch.setattr(pipeline, "gpu_lock", lambda **kwargs: nullcontext())
    return obs


@pytest.mark.parametrize("enabled, provider, reachable, during, probed", [
    (True, "openai_compat", False, "ollama", True), (True, "openai_compat", True, "openai_compat", True),
    (False, "openai_compat", False, "openai_compat", False), (True, "ollama", False, "ollama", False),
])
def test_whole_scan_switches_once_and_is_marked(
    cloud, observation, db_session, monkeypatch, enabled, provider, reachable, during, probed,
):
    cloud.s.vlm_local_fallback_enabled, cloud.s.vlm_provider = enabled, provider
    cloud.s.item_vlm_model, cloud.s.openrouter_api_key = "eşya", "x"
    probe = Mock(return_value=reachable)
    monkeypatch.setattr(pipeline, "vision_available", probe)
    seen = []
    monkeypatch.setattr(pipeline, "_process_photo", lambda *a: seen.append((get_settings().vlm_provider, get_settings().item_vlm_enabled)))
    pipeline.process_observation(observation.id)
    db_session.refresh(observation)
    assert seen == [(during, during == "openai_compat")] and probe.called is probed
    assert observation.status == "done" and observation.local_fallback is (probed and not reachable)
    assert cloud.s.vlm_provider == provider


def test_provider_is_restored_and_mark_kept_when_scan_fails(cloud, observation, db_session, monkeypatch):
    monkeypatch.setattr(pipeline, "vision_available", Mock(return_value=False))
    monkeypatch.setattr(pipeline, "_process_photo", Mock(side_effect=JobTimeoutException("süre")))
    with pytest.raises(JobTimeoutException):
        pipeline.process_observation(observation.id)
    db_session.refresh(observation)
    assert (observation.status, observation.local_fallback) == ("failed", True)
    assert cloud.s.vlm_provider == "openai_compat"


def test_fallback_is_off_by_default_and_visible_in_api(observation, db_session):
    assert Settings().vlm_local_fallback_enabled is False
    assert ObservationOut.model_validate(observation).local_fallback is False
    observation.local_fallback = True
    db_session.commit()
    assert ObservationOut.model_validate(observation).local_fallback is True
    row, = ui_reads.observations(db_session, 20, 0, None, True)
    assert (row.local_fallback, row.large_local_model) == (True, False)


@pytest.mark.parametrize("provider, reachable, large, configured, expected, fallback", [
    ("openai_compat", True, True, MODEL, ("ollama", MODEL), False),  # internet varken de seçilen model çalışır
    ("openai_compat", False, True, MODEL, ("ollama", MODEL), False),
    ("openai_compat", True, False, MODEL, ("openai_compat", "küçük"), False),
    ("openai_compat", False, False, MODEL, ("ollama", "küçük"), True),
    ("openai_compat", True, True, " ", ("openai_compat", "küçük"), False),
    ("ollama", True, True, MODEL, ("ollama", MODEL), False),
    ("ollama", True, False, MODEL, ("ollama", "küçük"), False),
])
def test_chosen_local_model_lasts_only_for_that_scan(
    cloud, observation, db_session, monkeypatch, provider, reachable, large, configured, expected, fallback,
):
    cloud.s.vlm_provider, cloud.s.vlm_model, cloud.s.vlm_large_model = provider, "küçük", configured
    observation.large_local_model = large
    db_session.commit()
    probe = Mock(return_value=reachable)
    monkeypatch.setattr(pipeline, "vision_available", probe)
    seen = []
    monkeypatch.setattr(pipeline, "_process_photo", lambda *a: seen.append((get_settings().vlm_provider, get_settings().vlm_model)))
    pipeline.process_observation(observation.id)
    assert seen == [expected] and observation.local_fallback is fallback
    assert (cloud.s.vlm_provider, cloud.s.vlm_model) == (provider, "küçük")
    if large and configured.strip():
        probe.assert_not_called()  # seçilmiş yerel taramada buluta deneme isteği de gitmez


@pytest.mark.parametrize("provider", ["openai_compat", "ollama"])
def test_model_switch_is_offered_when_large_model_is_configured(cloud, provider):
    cloud.s.vlm_provider, cloud.s.vlm_large_model = provider, MODEL
    assert cloud.s.large_model_available
    cloud.s.vlm_large_model = " "
    assert not cloud.s.large_model_available


@pytest.mark.parametrize("provider, order", [("ollama", ["burada", "başka odada"]), ("openai_compat", ["başka odada", "burada"])])
def test_local_search_starts_with_items_last_seen_in_this_room(db_session, provider, order):
    s = get_settings()
    s.vlm_provider, s.vlm_reference_search_enabled = provider, True
    here, there = Room(name="Salon"), Room(name="Mutfak")
    db_session.add_all([here, there])
    db_session.flush()
    obs = Observation(room_id=here.id, source=ObservationSource.photo)
    db_session.add(obs)
    for name, room in (("başka odada", there), ("burada", here)):
        item, desk = Item(name=name, detector_prompt="mug"), Anchor(room_id=room.id, name="Masa", detector_prompt="desk")
        item.references.append(ItemReference(image_path="a.jpg", bbox=[0, 0, 9, 9], embedding=[1.0] * EMBED_DIM))
        db_session.add_all([item, desk])
        db_session.flush()
        db_session.add(Sighting(item_id=item.id, observation_id=obs.id, anchor_id=desk.id, relation=Relation.on))
    db_session.commit()
    catalog = pipeline._prepare_catalog(db_session, obs, s, utcnow())
    assert [it.name for it in catalog.reference_items] == order

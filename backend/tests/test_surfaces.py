"""Yerde ve duvar rafında duran eşyalar: soru, karar kuralı, söyleyiş ve durum. Tarama akışı test_worker_safety_gates.py içindedir."""

import warnings
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
from PIL import Image

from app import llm, main
from app.config import Settings, get_settings
from app.db import get_session
from app.kinds import ANCHOR_KINDS, SURFACE_KINDS, surface_kind
from app.models import Anchor, Item, Observation, ObservationSource, Relation, Room, Sighting
from app.spatial import Box, describe
from app.textmatch import prompt_list
from app.whereabouts import last_seen, most_frequent, place_title
from app.worker import vlm
from app.worker.discovery import ANCHORS
from app.worker.vision import JobTimeoutException

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

PHOTO, BOX = Image.new("RGB", (100, 100)), Box(25, 25, 75, 75)


@pytest.fixture
def models(monkeypatch):
    """Ana modelin ve eşya modelinin sıradaki yanıtları. Fazladan istek testi düşürür."""
    settings = Settings(_env_file=None, vlm_provider="openai_compat", cloud_api_key="ana", item_vlm_model="eşya",
                        openrouter_api_key="ikinci")
    replies, asked = {"ana": [], "eşya": []}, []

    def chat(encoded, prompt, num_predict, *, item_settings=None):
        name = "ana" if item_settings is None else "eşya"
        asked.append(name)
        assert prompt == vlm.surface_question("çanta") and num_predict == 8
        answer = replies[name].pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(vlm, "get_settings", lambda: settings)
    monkeypatch.setattr(vlm, "_chat", chat)

    def ask(item_replies, main_replies=()):
        replies["ana"], replies["eşya"] = list(main_replies), list(item_replies)
        asked.clear()
        answer = vlm.ask_surface(PHOTO, BOX, "çanta")
        assert not replies["ana"] and not replies["eşya"], "beklenen istek yapılmadı"
        return answer, list(asked)

    ask.settings = settings
    return ask


@pytest.mark.parametrize("item_reply, main_replies, expected", [
    ("floor", ["floor"], "floor"), ("Wallshelf.", ["wallshelf"], "wallshelf"),
    ("floor", ["furniture"], None), ("floor", ["wallshelf"], None), ("wallshelf", ["unsure"], None),
    ("floor", [None, "belki"], None), ("floor", [None, "floor"], "floor"),
    # Pahalı ana modele sorulmaz.
    ("furniture", [], "furniture"), ("hanging", [], "hanging"), ("unsure", [], None), ("bilmem", [], None), (None, [], None),
])
def test_cheap_model_is_asked_first_and_both_must_agree(models, item_reply, main_replies, expected):
    assert models([item_reply], main_replies) == (expected, ["eşya"] + ["ana"] * len(main_replies))


@pytest.mark.parametrize("provider", ["openai_compat", "ollama"])
@pytest.mark.parametrize("answer, expected", [("floor", "floor"), ("wallshelf", None), ("furniture", "furniture")])
def test_single_model_is_trusted_only_for_floor(models, provider, answer, expected):
    models.settings.vlm_provider, models.settings.item_vlm_model = provider, ""
    assert models([], [answer]) == (expected, ["ana"])
    assert models([], [None, answer]) == (expected, ["ana"] * 2)


def test_item_model_failures_close_the_question(models):
    with vlm.vlm_budget(60):
        assert models([None])[0] is None
        assert models(["unsure"])[0] is None  # geçerli cevap hata sayılmaz, sayaç sıfırlanır
        for _ in range(vlm.ITEM_FAILURE_LIMIT):
            assert models([None])[0] is None
        assert models([]) == (None, [])  # iki görüş alınamaz, ana modele boşuna sorma


def test_main_model_failure_does_not_count_against_item_model(models):
    with vlm.vlm_budget(60):
        for _ in range(vlm.ITEM_FAILURE_LIMIT + 1):
            assert models(["floor"], [None, None]) == (None, ["eşya", "ana", "ana"])


def test_expired_budget_and_job_timeout(models):
    with vlm.vlm_budget(0):
        assert models([]) == (None, [])
    for replies in (([JobTimeoutException("süre")],), (["floor"], [JobTimeoutException("süre")])):
        with pytest.raises(JobTimeoutException):
            models(*replies)


@pytest.mark.parametrize("text, expected", [
    ("Floor.", "floor"), ("**wallshelf**", "wallshelf"), ("<think>desk?</think> furniture", "furniture"),
    ("hanging (on a hook)", "hanging"), ("unsure", "unsure"), ("on the floor", None), ("wall shelf", None), ("", None),
])
def test_only_listed_first_word_is_accepted(text, expected):
    assert vlm.parse_surface(text) == expected


def test_measured_question_is_unchanged():
    assert vlm.surface_question("bag") == (
        "Look at the object inside the red box (it is a bag). What is it resting on? "
        "Answer with exactly one word from this list: floor (directly on the floor or on a rug), "
        "wallshelf (a shelf mounted on the wall that does not reach the floor), "
        "furniture (on or inside a desk, table, bed, chair, sofa, cabinet, bookcase, stand or windowsill), "
        "hanging (hung on a wall, hook, ceiling or another object), unsure.")


def test_surfaces_stay_out_of_detection_kinds():
    assert [surface_kind(kind.detector_prompt) for kind in SURFACE_KINDS] == list(SURFACE_KINDS)
    assert surface_kind(" Floor ") == SURFACE_KINDS[0]
    assert not any(map(surface_kind, ["floor lamp", "floor, desk", "floating shelf", "shelf", ""]))
    words = {word for kind in SURFACE_KINDS for word in prompt_list(kind.detector_prompt)}
    assert words.isdisjoint(ANCHORS) and {k.type for k in SURFACE_KINDS}.isdisjoint(k.type for k in ANCHOR_KINDS)


@pytest.mark.parametrize("relation, name, detail, text, title", [
    (Relation.on, "Zemin", None, "yerde", "Yerde"),
    (Relation.on, " zemin ", {"neighbors": ["çalışma masası"]}, "yerde, çalışma masası yanında",
     "Yerde, çalışma masasının yanında"),
    (Relation.on, "Duvar rafı", None, "duvar rafında", "Duvar rafında"),
    (Relation.on, "Parke", None, "Parke üstünde", "Parkenin üstünde"),  # kullanıcı yeniden adlandırdı
    (Relation.under, "Duvar rafı", None, "Duvar rafı altında", "Duvar rafının altında"),
    (Relation.inside, "Duvar rafı", {"shelf_level": 2}, "Duvar rafı, alttan 2. raf", "Duvar rafında alttan 2. raf"),
])
def test_natural_wording(relation, name, detail, text, title):
    assert describe(relation, name, detail) == text
    assert place_title(relation, name, detail) == title


@pytest.fixture
def home(db_session, monkeypatch):
    room = Room(name="oda")
    anchors = [Anchor(room=room, name=name, detector_prompt=prompt, shelf_levels=levels) for name, prompt, levels in (
        ("Kitaplık", "bookshelf", 4), ("Zemin", "floor", None), ("Duvar rafı", "wall shelf", None))]
    items = [Item(name=name, detector_prompt="x") for name in ("roman", "çanta", "saksı")]
    db_session.add_all([*anchors, *items])
    db_session.flush()
    obs = Observation(room_id=room.id, source=ObservationSource.photo)
    db_session.add(obs)
    db_session.flush()
    for item, anchor, relation in zip(items, anchors, (Relation.inside, Relation.on, Relation.on), strict=True):
        db_session.add(Sighting(item_id=item.id, observation_id=obs.id, anchor_id=anchor.id, relation=relation,
                                detail={}, seen_at=datetime(2026, 12, 25, 12, tzinfo=timezone.utc)))
    db_session.commit()
    monkeypatch.setitem(main.app.dependency_overrides, get_session, lambda: db_session)
    monkeypatch.setattr(llm, "_generate", Mock(side_effect=AssertionError("Model çağrılmamalı")))
    return TestClient(main.app), items


@pytest.mark.parametrize("question, answer", [
    ("Zeminde ne var?", "Zeminde şu eşyalar görünüyor: çanta."),
    ("Zeminin üstünde ne var?", "Zeminin üstünde şu eşyalar görünüyor: çanta."),
    ("Duvar rafında ne var?", "Duvar rafında şu eşyalar görünüyor: saksı."),
    ("Kitaplıkta ne var?", "Kitaplıkta şu eşyalar görünüyor: roman."),
])
def test_contents_questions_know_surfaces(home, question, answer):
    client, _ = home
    assert client.post("/ask", json={"question": question}).json()["answer"] == answer


def test_answers_and_history_use_the_same_words(home, db_session):
    client, (_, bag, _) = home
    assert last_seen(db_session, bag.id).title == "Yerde"
    assert most_frequent(db_session, bag.id)[0].text == "yerde"
    assert client.post("/ask", json={"question": "Çanta nerede?"}).json()["answer"].endswith("görüldü: yerde.")


@pytest.mark.parametrize("enabled, vlm_enabled, budget, active", [
    (True, True, 300, True), (False, True, 300, False), (True, False, 300, False), (True, True, 0, False),
])
def test_status_shows_when_surface_question_is_active(monkeypatch, db_session, enabled, vlm_enabled, budget, active):
    for name, value in (("SURFACE_CHECK_ENABLED", enabled), ("VLM_ENABLED", vlm_enabled), ("VLM_BUDGET_SECONDS", budget)):
        monkeypatch.setenv(name, str(value))
    get_settings.cache_clear()
    assert get_settings().surface_check_active is active

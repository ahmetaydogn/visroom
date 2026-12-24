"""Raftan kitap listesi. Yalnızca yapay görüntüler ve taklit sağlayıcı kullanılır."""

import json
from contextlib import nullcontext
from datetime import datetime
from unittest.mock import Mock

import httpx
import pytest
from PIL import Image

from app import cloud_ai, kitap_listesi_dene
from app.book_candidates import BOOK_PROMPT, SpineLine, book_prompt, parse_book_candidates
from app.config import get_settings
from app.models import Anchor, Item, Observation, ObservationSource, Relation, Room, Sighting
from app.spatial import Box
from app.worker import pipeline, vlm
from app.worker.vision import Detection

NOW = datetime(2026, 1, 1, 12, 30)
BBOX = [10, 20, 90, 620]  # okunabilir en alçak kat


def line(text="HOBBIT", aid=7, level=2, confidence=0.8):
    return SpineLine(text, aid, level, BBOX, confidence)


def book(title="Hobbit", *indices, author=None, sure=True):
    return {"title": title, "author": author, "sure": sure, "lines": list(indices)}


def answer(*books):
    return json.dumps({"books": books})


def parse(lines, *books):
    return parse_book_candidates(answer(*books), lines, NOW)


@pytest.mark.parametrize("indices", [[], [-1], [1], [0, 1], ["0"], [0.0], [False], [None], [[]]])
def test_invalid_lines_are_not_evidence(indices):
    assert parse([line()], book("Hobbit", *indices)) == []


def test_title_must_occur_in_cited_lines_only():
    lines = [line("HOBBIT"), line("DUNE SAPKINLARI"), line("YÜZÜKLERİN"), line("EFENDİSİ"), line("Notre-Dame de París")]
    books = parse(lines, book("Hobbit", 0), book("Dune", 0), book("Dune Mesihi", 1), book("Sap", 1),
                  book("Yuzuklerin Efendisi", 2, 3), book("Notre Dame de Paris", 4, sure=False))
    assert [b["title"] for b in books] == ["Hobbit", "Yuzuklerin Efendisi", "Notre Dame de Paris"]
    assert books[0] == dict(key="book-1", title="Hobbit", author=None, sure=True, anchor_id=7,
                            shelf_level=2, bbox=BBOX, confidence=0.8, readable=True, seen_at=NOW.isoformat())
    assert books[-1]["sure"] is False


def test_merge_authors_and_separate_volumes():
    lines = [line("İnce Memed I"), line("INCE MEMED I"), line("İnce Memed II"), line("Gece"), line("Gece")]
    result = parse(lines, book("İnce Memed I", 0, sure=False), book("INCE MEMED I", 1, author="Yaşar Kemal"),
                   book("İnce Memed II", 2), book("Gece", 3, author="İlhan"), book("GECE", 4, author="Ayşe"),
                   book("Gece", 3, author="ILHAN"))
    assert [(b["title"], b["author"]) for b in result] == [
        ("İnce Memed I", "Yaşar Kemal"), ("İnce Memed II", None), ("Gece", "İlhan"), ("GECE", "Ayşe"),
    ]
    assert result[0]["sure"] and len({b["key"] for b in result}) == 4


@pytest.mark.parametrize("aid,level,expected", [
    (7, 2, (7, 2)), (7, 3, (7, None)), (7, None, (7, None)), (8, 2, (None, None)),
])
@pytest.mark.parametrize("merged", [False, True])
def test_location_across_bands_and_frames(aid, level, expected, merged):
    other = SpineLine("Hobbit", aid, level, [1, 2, 3, 4], 0.9)
    rows = [book("Hobbit", 0), book("HOBBIT", 1)] if merged else [book("Hobbit", 0, 1)]
    result, = parse([line(), other], *rows)
    assert (result["anchor_id"], result["shelf_level"]) == expected
    assert result["bbox"] == (other.bbox if aid == 7 else None)
    assert result["confidence"] == 0.9


@pytest.mark.parametrize("body", ["", "{", "null", "[]", "{}", '{"books":{}}', '{"books":[{"sure":"true"}]}'])
def test_bad_list_is_retryable(body):
    with pytest.raises(ValueError):
        parse_book_candidates(body, [line()], NOW)


@pytest.fixture
def chat(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "vlm_provider", "openai_compat")
    monkeypatch.setattr(s, "cloud_vlm_model", "gorsel-model")
    stub = Mock()
    monkeypatch.setattr(cloud_ai, "chat_completion", stub)
    return stub


def test_one_numbered_message_with_limit_retry_and_common_budget(chat):
    lines = [line("ilk\nsatır"), *[line() for _ in range(300)]]
    chat.side_effect = ["bozuk", answer(book("Hobbit", 299), book("Hobbit", 300, author="Uydurma"))]
    with vlm.vlm_budget(21):
        result, = vlm.clean_book_candidates(lines, NOW)
    assert result["author"] is None and chat.call_count == 2
    prompt = book_prompt(lines)
    assert prompt.splitlines() == [BOOK_PROMPT, "0. ilk satır", *[f"{i}. HOBBIT" for i in range(1, 300)]]
    for call in chat.call_args_list:
        assert call.args == ([{"role": "user", "content": prompt}],)
        assert call.kwargs["model"] == "gorsel-model" and call.kwargs["temperature"] == 0
        assert call.kwargs["max_tokens"] == 4096 and 0 < call.kwargs["timeout"] <= 21


def test_budget_exhaustion_and_empty_list(chat):
    with vlm.vlm_budget(0):
        assert vlm.clean_book_candidates([line()], NOW) == []
    assert vlm.clean_book_candidates([], NOW) == []
    chat.assert_not_called()
    chat.return_value = answer()
    assert vlm.clean_book_candidates([line()], NOW) == []
    chat.assert_called_once()


@pytest.fixture
def scene(db_session, monkeypatch, tmp_path):
    room = Room(name="Salon")
    shelf = Anchor(room=room, name="Raf", detector_prompt="bookshelf", shelf_levels=2)
    db_session.add(shelf)
    db_session.flush()
    path = tmp_path / "raf.png"
    Image.new("RGB", (200, 240)).save(path)
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path=str(path), created_at=NOW)
    db_session.add(obs)
    db_session.commit()
    monkeypatch.setattr(get_settings(), "max_image_side", 120)
    monkeypatch.setattr(get_settings(), "support_prompts", [])
    v = Mock()
    v.detect.return_value = [Detection("bookshelf", Box(5, 10, 95, 110), 0.85)]
    v.depth_map.return_value = None
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    monkeypatch.setattr(pipeline, "gpu_lock", lambda **kw: nullcontext())
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", Mock())
    return obs, shelf, v


@pytest.mark.parametrize("video", [False, True])
def test_empty_catalog_reads_only_selected_bands_and_cleans_once(scene, chat, monkeypatch, db_session, video):
    obs, shelf, v = scene
    if video:
        obs.source = ObservationSource.video
        db_session.commit()
        frames = [Image.new("RGB", (200, 240)) for _ in range(6)]
        monkeypatch.setattr(pipeline, "extract_keyframes", Mock(return_value=frames))
        monkeypatch.setattr(pipeline, "read_creation_time", lambda path: NOW)
    calls = 6 if video else 2
    chat.side_effect = ['["HOBBIT"]', '["DUNE"]'] * (calls // 2) + [answer(book("Hobbit", 0), book("Dune", 1))]
    pipeline.process_observation(obs.id)
    db_session.expire_all()
    assert obs.status == "done" and chat.call_count == calls + 1
    assert db_session.query(Item).count() == db_session.query(Sighting).count() == 0
    assert [(b["title"], b["shelf_level"], b["anchor_id"]) for b in obs.book_candidates] == [
        ("Hobbit", 1, shelf.id), ("Dune", 2, shelf.id),
    ]
    assert obs.book_candidates[0]["bbox"] == [10, 112, 190, 220]
    assert obs.book_candidates[0]["seen_at"] == NOW.isoformat()
    content = chat.call_args.args[0][0]["content"]
    assert content.splitlines()[1:] == [f"{i}. {'HOBBIT' if i % 2 == 0 else 'DUNE'}" for i in range(calls)]
    assert v.unload.called


@pytest.mark.parametrize("replies,expected", [
    (["bozuk", "bozuk"], 4), ([httpx.ReadTimeout("zaman aşımı")], 3),
])
def test_cleaning_failure_still_finishes_scan(scene, chat, replies, expected, db_session):
    obs, _, _ = scene
    db_session.add(Item(name="Hobbit", detector_prompt="book"))
    db_session.commit()
    chat.side_effect = ['["HOBBIT"]', '[]', *replies]
    pipeline.process_observation(obs.id)
    assert obs.status == "done" and obs.book_candidates == []
    assert chat.call_count == expected and db_session.query(Sighting).one().item.name == "Hobbit"


@pytest.mark.parametrize("provider,enabled,registered,count", [
    ("ollama", True, False, 0), ("ollama", True, True, 2), ("openai_compat", False, True, 0),
])
def test_no_extra_requests_locally_or_when_disabled(scene, db_session, monkeypatch, provider, enabled, registered, count):
    obs, _, _ = scene
    monkeypatch.setattr(get_settings(), "vlm_enabled", enabled)
    monkeypatch.setattr(get_settings(), "vlm_provider", provider)
    if registered:
        db_session.add(Item(name="Dune", detector_prompt="book"))
        db_session.commit()
    read = Mock(return_value="[]")
    monkeypatch.setattr(vlm, "_chat", read)
    clean = Mock()
    monkeypatch.setattr(cloud_ai, "chat_completion", clean)
    pipeline.process_observation(obs.id)
    assert read.call_count == count and obs.book_candidates is None
    assert vlm.clean_book_candidates([line()], NOW) == []
    clean.assert_not_called()


@pytest.mark.parametrize("video", [False, True])
def test_known_books_do_not_prevent_listing_and_piles_are_excluded(scene, monkeypatch, chat, db_session, video):
    obs, shelf, v = scene
    known = Item(name="Dune", detector_prompt="book")
    db_session.add(known)
    if video:
        obs.source = ObservationSource.video
        frames = [Image.new("RGB", (200, 240)) for _ in range(2)]
        monkeypatch.setattr(pipeline, "extract_keyframes", Mock(return_value=frames))
        monkeypatch.setattr(pipeline, "read_creation_time", lambda path: NOW)
    db_session.commit()
    match = pipeline._match_frame

    def locate(v, frame, catalog, obs, threshold):
        match(v, frame, catalog, obs, threshold)
        frame.book_boxes.append((Box(0, 0, 4, 5), 0.9))
        if not video or frame.image is frames[0]:
            frame.sightings.append(Sighting(
                item_id=known.id, observation_id=obs.id, anchor_id=shelf.id, relation=Relation.inside,
                confidence=0.85, detail={}, seen_at=NOW,
            ))

    monkeypatch.setattr(pipeline, "_match_frame", locate)
    count = 2 if video else 1
    chat.side_effect = ['["HOBBIT"]', '[]'] * count + [answer(book("Hobbit", 0))]
    pipeline.process_observation(obs.id)
    assert chat.call_count == 2 * count + 1 and obs.book_candidates[0]["anchor_id"] == shelf.id
    assert db_session.query(Sighting).one().item_id == known.id


def test_desktop_pile_text_never_enters_shelf_list(scene, chat, db_session):
    obs, shelf, v = scene
    db_session.add(Item(name="Dune", detector_prompt="book"))
    db_session.commit()
    v.detect.return_value.append(Detection("book", Box(0, 0, 4, 5), 0.9))
    chat.side_effect = ['["HOBBIT"]', '[]', '["Masada"]', answer(book("Hobbit", 0))]
    pipeline.process_observation(obs.id)
    assert chat.call_count == 4 and obs.book_candidates[0]["anchor_id"] == shelf.id
    assert chat.call_args.args[0][0]["content"] == BOOK_PROMPT + "\n0. HOBBIT"


def test_cleaning_shares_remaining_budget_with_ocr(scene, chat, monkeypatch):
    obs, _, _ = scene
    clock = Mock()
    clock.monotonic.return_value = 0
    monkeypatch.setattr(vlm, "time", clock)
    monkeypatch.setattr(get_settings(), "vlm_budget_seconds", 50)

    def reply(*args, **kwargs):
        clock.monotonic.return_value += 20
        return '["HOBBIT"]' if chat.call_count < 3 else "bozuk"

    chat.side_effect = reply
    pipeline.process_observation(obs.id)
    assert obs.status == "done" and obs.book_candidates == []
    assert [call.kwargs["timeout"] for call in chat.call_args_list] == [50, 30, 10]


def test_reverse_reading_retains_existing_raw_lines_without_an_extra_call(chat, monkeypatch):
    monkeypatch.setattr(vlm, "needs_vertical_rotation", lambda part: True)
    chat.side_effect = ['["Hobbit"]', '["Dune"]']
    lines = []
    found = pipeline.read_shelf_bands(Image.new("RGB", (100, 100)), Box(0, 0, 100, 90),
                                      1, 2, 0.9, [(5, ["Dune"])], lines)
    assert found == [(5, None, [0, 0, 100, 90])]
    assert [r.text for r in lines] == ["Hobbit", "Dune"]
    assert all(r.shelf_level is None for r in lines) and chat.call_count == 2


def test_tool_refuses_holdout_and_local_provider(tmp_path, monkeypatch):
    folder = tmp_path / "alt"
    folder.mkdir()
    (folder / "raf.jpg").touch()
    detector = Mock()
    monkeypatch.setattr(kitap_listesi_dene, "local_detector", detector)
    with pytest.raises(ValueError, match="VLM_PROVIDER"):
        kitap_listesi_dene.evaluate(folder, levels=2)
    (tmp_path / "_DOKUNMA.txt").touch()
    with pytest.raises(ValueError, match="dokunulmamış"):
        kitap_listesi_dene.evaluate(folder, levels=2)
    detector.assert_not_called()


def test_tool_lists_each_photo_and_counts_both_kinds_of_tokens(tmp_path, monkeypatch, chat, capsys):
    for name in ("a.png", "b.png"):
        Image.new("RGB", (100, 100)).save(tmp_path / name)
    v = Mock()
    v.detect.return_value = [Detection("bookshelf", Box(10, 10, 90, 90), 0.9)]
    monkeypatch.setattr(kitap_listesi_dene, "local_detector", lambda: nullcontext(v))
    replies = iter(['["HOBBIT"]', "[]", "bozuk", answer(book("Hobbit", 0))])

    def respond(*a, usage, **kw):
        usage.add({"prompt_tokens": 8, "completion_tokens": 4})
        return next(replies)

    chat.side_effect = respond
    kitap_listesi_dene.main([str(tmp_path), "--limit", "1", "--levels", "2"])
    output = capsys.readouterr().out
    assert "a.png" in output and "b.png" not in output
    assert "Hobbit · 1. raf" in output and "girdi 32, çıktı 16, toplam 48" in output


@pytest.mark.parametrize("wrap", ["```json\n%s\n```", "```\n%s\n```", "Here is the clean list: %s"])
def test_book_list_in_code_block_or_sentence_is_read(wrap):
    lines = [line("HOBBIT")]
    text = wrap % '{"books": [{"title": "Hobbit", "author": null, "lines": [0], "sure": true}]}'
    book, = parse_book_candidates(text, lines, NOW)
    assert (book["title"], book["shelf_level"], book["sure"]) == ("Hobbit", 2, True)


@pytest.mark.parametrize("heights, sure", [([599], False), ([600], True), ([300, 700], True), ([300, 599], False)])
def test_small_shelf_is_never_preselected(heights, sure):
    """Sırtlar okunmayacak kadar küçükken model gerçek kitap adları uyduruyor: kullanıcı kendisi işaretlesin."""
    lines = [SpineLine("HOBBIT", 7, 2, [10, 20, 90, 20 + h], 0.8) for h in heights]
    result, = parse(lines, book("Hobbit", *range(len(heights))))
    assert (result["title"], result["sure"], result["readable"]) == ("Hobbit", sure, sure)


@pytest.mark.parametrize("level, width, sure", [(None, 1600, True), (None, 1599, False), (2, 3000, False)])
def test_close_up_of_a_few_shelves_counts_as_readable(level, width, sure):
    """Kesik kitaplık görünmeyen katlara da bölünür, alçak bant uzaktan çekildiği anlamına gelmez."""
    result, = parse([SpineLine("HOBBIT", 7, level, [0, 0, width, 420], 0.8)], book("Hobbit", 0))
    assert (result["sure"], result["readable"]) == (sure, sure)

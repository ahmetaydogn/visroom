"""Oda önerisi denetimini gerçek model, kuyruk ve ağ olmadan çalıştır."""

import base64
import json
from contextlib import contextmanager, nullcontext
from io import BytesIO
from threading import Barrier, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from PIL import Image

from app.config import get_settings
from app.drafts import Draft, DraftFiles, Photo
from app.kinds import ANCHOR_KINDS, CHECK_LABELS, CHECK_RENAMES, ITEM_KINDS, renamed_kind
from app.models import Anchor, Room
from app.spatial import Box
from app.worker import discovery, vlm
from app.worker.vision import Detection

CUP = Detection("cup", Box(200, 180, 300, 230), 0.90)
DOUBT = '{"object":"  tuvalet\\nkağıdı\\u0000  ", "correct":false}'
OK = '{"object":"bardak","correct":true}'


@pytest.fixture
def setup(db_session, monkeypatch):
    settings = get_settings()
    assert not settings.setup_check_enabled
    settings.setup_check_enabled = True
    settings.vlm_provider = "openai_compat"
    settings.vlm_enabled = False
    settings.vlm_budget_seconds = 0  # Kurulumun süresi ayrı.
    settings.cloud_vlm_model = "ana"
    files = DraftFiles(settings.media_dir, "a" * 32)
    files.directory.mkdir(parents=True)
    photo = Photo(filename="b" * 32 + ".png", width=1000, height=800)
    Image.new("RGB", (1000, 800), "white").save(files.directory / photo.filename)
    files.save(Draft(photos=[photo]))
    detections = [CUP]
    events = []

    @contextmanager
    def lock():
        events.append("kilitlendi")
        try:
            yield
        finally:
            events.append("bırakıldı")

    vision = Mock()
    vision.unload.side_effect = lambda: events.append("boşaltıldı")
    monkeypatch.setattr(discovery, "gpu_lock", lock)
    monkeypatch.setattr(discovery, "unload_ollama_if_loaded", Mock())
    monkeypatch.setattr(discovery, "Vision", lambda: vision)
    monkeypatch.setattr(discovery, "detect_photo", lambda *args: discovery.PhotoDetections(1000, 800, detections))
    monkeypatch.setattr(discovery, "SessionLocal", lambda: nullcontext(db_session))
    chat = Mock(return_value=OK)
    monkeypatch.setattr(vlm.cloud_ai, "chat_completion", chat)

    def run():
        discovery.discover_room(files.id)
        draft = files.load()
        assert draft.status == "done" and draft.error is None
        return draft.suggestions

    return SimpleNamespace(s=settings, files=files, events=events, detections=detections, chat=chat, run=run)


@pytest.mark.parametrize("provider,enabled", [("ollama", True), ("openai_compat", False)])
def test_disabled_has_no_calls_or_crops(setup, provider, enabled, monkeypatch, ollama_post):
    setup.s.vlm_provider, setup.s.setup_check_enabled = provider, enabled
    crop = Mock()
    monkeypatch.setattr(discovery, "_check_crop", crop)
    row, = setup.run()
    assert row.selected and row.check is row.check_object is None
    crop.assert_not_called()
    setup.chat.assert_not_called()
    ollama_post.assert_not_called()


def test_exact_prompt_crop_and_doubt_after_gpu_release(setup):
    assert CHECK_LABELS.keys() == {kind.type for kind in ANCHOR_KINDS + ITEM_KINDS}

    def respond(*args, **kwargs):
        setup.events.append("denetim")
        return DOUBT

    setup.chat.side_effect = respond
    row, = setup.run()
    assert setup.events == ["kilitlendi", "boşaltıldı", "bırakıldı", "denetim"]
    assert (row.check, row.check_object, row.selected) == ("doubt", "tuvalet kağıdı", False)
    assert row.name == "Bardak" and row.bbox == (200, 180, 300, 230)
    public, = setup.files.public(setup.files.load())["suggestions"]
    assert (public["check"], public["check_object"]) == ("doubt", "tuvalet kağıdı")
    setup.chat.assert_called_once()
    args, kwargs = setup.chat.call_args
    assert kwargs["temperature"] == 0 and kwargs["max_tokens"] == 200 and 0 < kwargs["timeout"] <= 60
    text, image = args[0][0]["content"]
    assert text["text"] == (
        'An automatic detector, which is often wrong, labelled the object inside the red box as "drinking cup, mug or glass". '
        'Look at the object itself, not at things next to it. First name what it really is, then decide whether the label '
        'is correct. A partly visible, dark or blurry object of that kind is still correct. '
        'Return ONLY JSON: {"object": "what it is, in Turkish, at most 4 words", "correct": true or false}'
    )
    prefix, data = image["image_url"]["url"].split(",")
    assert prefix == "data:image/jpeg;base64"
    with Image.open(BytesIO(base64.b64decode(data))) as crop:
        # 100×50 kutuya dört tarafta 40 px pay, sonra 180×130 → 320×231.
        assert crop.format == "JPEG" and crop.size == (320, 231)
        r, g, b = crop.getpixel((72, 100))
        assert r > 190 and g < 90 and b < 90
        assert min(crop.getpixel((160, 115))) > 240


@pytest.mark.parametrize("box,size", [
    (Box(200, 200, 400, 350), (360, 310)),
    (Box(0, 0, 1000, 800), (640, 512)),
    (Box(0, 0, 100, 100), (320, 320)),
])
def test_crop_clips_to_original_and_preserves_aspect(box, size):
    image = Image.new("RGB", (1000, 800), "white")
    piece = discovery._check_crop(image, box)
    assert piece.size == size
    if box.x1 == 0:
        assert piece.getpixel((0, 0)) == (255, 0, 0)
    assert image.getpixel((0, 0)) == (255, 255, 255)


def test_positive_never_preselects_and_old_draft_still_opens(setup):
    setup.detections.append(Detection("closet", Box(400, 100, 800, 700), 0.98))
    setup.chat.return_value = json.dumps({"object": "a" * 70, "correct": True})
    wardrobe, cup = setup.run()
    assert setup.chat.call_count == 2
    assert wardrobe.check == cup.check == "ok"
    assert wardrobe.check_object == cup.check_object == "a" * 40
    assert not wardrobe.selected and cup.selected
    path = setup.files.file("draft.json")
    old = json.loads(path.read_text(encoding="utf-8"))
    for row in old["suggestions"]:
        del row["check"], row["check_object"]
    path.write_text(json.dumps(old), encoding="utf-8")
    old_rows = setup.files.load().suggestions
    assert all(s.check is s.check_object is None for s in old_rows)
    assert [s.selected for s in old_rows] == [False, True]


@pytest.mark.parametrize("reply", [
    "bozuk", "[]", '{"object":"rulo","correct":0}', '{"object":"rulo","correct":"false"}',
    '{"correct":false}', '{"object":"  ","correct":false}', '{"object":1,"correct":false}',
    httpx.ReadTimeout("gizli yanıt"), httpx.ConnectError("gizli yanıt"),
])
def test_bad_main_answer_keeps_suggestion_and_finishes(setup, reply, caplog):
    setup.chat.side_effect = [reply]
    row, = setup.run()
    assert row.selected and row.check is row.check_object is None
    setup.chat.assert_called_once()
    assert "gizli yanıt" not in caplog.text


@pytest.mark.parametrize("failure", ["bozuk", httpx.ConnectError("kapalı")])
def test_fallback_reuses_crop_and_respects_remaining_time(setup, monkeypatch, failure):
    setup.s.item_vlm_model = "eşya"
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(vlm, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def reply(*args, **kwargs):
        if kwargs["model"] == "eşya":
            clock.now = 26
            if isinstance(failure, Exception):
                raise failure
            return failure
        return DOUBT

    setup.chat.side_effect = reply
    row, = setup.run()
    assert not row.selected and row.check == "doubt"
    first, second = setup.chat.call_args_list
    assert first.args == second.args
    assert [(c.kwargs["model"], c.kwargs["timeout"]) for c in (first, second)] == [("eşya", 30), ("ana", 34)]


def test_shared_deadline_ignores_late_answer_and_stops_waiting_checks(setup, monkeypatch, caplog):
    monkeypatch.setattr(discovery, "CHECK_WORKERS", 1)
    setup.detections.append(Detection("bottle", Box(500, 120, 600, 250), 0.9))
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(vlm, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def respond(*args, **kwargs):
        clock.now = 60
        return DOUBT

    setup.chat.side_effect = respond
    rows = setup.run()
    assert len(rows) == 2 and all(r.selected and r.check is None for r in rows)
    setup.chat.assert_called_once()
    assert caplog.text.count("VLM süre bütçesi") == 1


def test_cancel_during_check_does_not_restore_draft_or_fallback(setup):
    setup.s.item_vlm_model = "eşya"

    def cancel(*args, **kwargs):
        setup.files.discard()
        raise httpx.ReadTimeout("iptal")

    setup.chat.side_effect = cancel
    discovery.discover_room(setup.files.id)
    assert not setup.files.directory.exists()
    setup.chat.assert_called_once()


def test_check_uses_original_video_frame_with_best_detection(setup, monkeypatch):
    video = "c" * 32 + ".mp4"
    (setup.files.directory / video).write_bytes(b"video")
    setup.files.save(Draft(video=video), update=True)
    frames = [Image.new("RGB", (1000, 800), color) for color in ("white", "blue")]
    monkeypatch.setattr(discovery, "extract_keyframes", Mock(return_value=frames))
    monkeypatch.setattr(discovery, "detect_photo", Mock(side_effect=[
        discovery.PhotoDetections(1000, 800, [Detection("cup", CUP.box, 0.7)]),
        discovery.PhotoDetections(1000, 800, [CUP]),
    ]))
    row, = setup.run()
    assert row.photo_index == 1 and row.check == "ok"
    setup.chat.assert_called_once()
    url = setup.chat.call_args.args[0][0]["content"][1]["image_url"]["url"]
    with Image.open(BytesIO(base64.b64decode(url.split(",")[1]))) as crop:
        r, g, b = crop.getpixel((160, 115))
        assert r < 20 and g < 20 and b > 235


def test_setup_switches_to_main_after_two_errors_and_preserves_failed_rows(setup, monkeypatch, caplog):
    monkeypatch.setattr(discovery, "CHECK_WORKERS", 1)
    setup.s.item_vlm_model = "eşya"
    setup.detections.extend([
        Detection("cup", Box(400, 150, 500, 230), 0.8),
        Detection("cup", Box(600, 150, 700, 230), 0.7),
    ])
    setup.chat.side_effect = [httpx.ConnectError("kapalı"), OK, "geçersiz", httpx.ReadTimeout("hata"), DOUBT]
    rows = setup.run()
    assert [(r.check, r.selected) for r in rows] == [("ok", True), (None, True), ("doubt", False)]
    assert [c.kwargs["model"] for c in setup.chat.call_args_list] == ["eşya", "ana", "eşya", "ana", "ana"]
    assert caplog.text.count("art arda iki kez") == 1


def test_job_timeout_cancels_waiting_checks_and_marks_draft_failed(setup, monkeypatch):
    monkeypatch.setattr(discovery, "CHECK_WORKERS", 1)
    setup.detections.append(Detection("cup", Box(400, 150, 500, 230), 0.8))
    setup.s.item_vlm_model = "eşya"
    error = vlm.JobTimeoutException("iş süresi doldu")
    setup.chat.side_effect = error
    with pytest.raises(vlm.JobTimeoutException) as caught:
        discovery.discover_room(setup.files.id)
    assert caught.value is error
    setup.chat.assert_called_once()
    assert setup.files.load().status == "failed"


def test_eight_parallel_checks_share_one_budget(setup):
    setup.detections[:] = [
        Detection(word, Box(50 + i * 90, 150, 100 + i * 90, 220), 0.9)
        for i, word in enumerate(["cup", "bottle", "wallet", "keys", "backpack", "glasses", "pen", "tablet", "mouse"])
    ]
    lock, barrier = Lock(), Barrier(8, timeout=5)
    active = peak = 0
    budgets = []

    def respond(*args, **kwargs):
        nonlocal active, peak
        with lock:
            budgets.append(vlm._budget.get())
            index = len(budgets)
            active += 1
            peak = max(peak, active)
        if index <= 8:
            barrier.wait()
        with lock:
            active -= 1
        return OK

    setup.chat.side_effect = respond
    rows = setup.run()
    assert len(rows) == setup.chat.call_count == 9 and all(r.check == "ok" for r in rows)
    assert peak == 8 and budgets[0].seconds == 60 and all(b is budgets[0] for b in budgets)


@pytest.mark.parametrize("wrap", ["```json\n%s\n```", "Yanıt: %s"])
def test_answer_in_code_block_or_sentence_is_read(setup, wrap):
    setup.chat.return_value = wrap % DOUBT
    suggestion, = setup.run()
    assert (suggestion.check, suggestion.check_object, suggestion.selected) == ("doubt", "tuvalet kağıdı", False)
    assert setup.chat.call_count == 1


@pytest.mark.parametrize("reply,selected", [
    ('{"object":"sandalye","correct":true}', True), ('{"object":"mor lamba","correct":false}', False), ("bozuk", False),
])
def test_only_a_confirmed_weak_chair_is_preselected(setup, reply, selected):
    setup.detections[:] = [
        Detection("chair", Box(100, 100, 400, 500), 0.39), Detection("bed", Box(500, 300, 900, 700), 0.39),
    ]
    setup.chat.return_value = reply
    chair, bed = setup.run()
    assert (chair.type, chair.selected) == ("chair", selected)
    assert (bed.type, bed.selected) == ("bed", False)


@pytest.mark.parametrize("kind_type,answer,expected", [
    ("sofa", "yatak ve yorgan", "Yatak"), ("sofa", "yatak veya koltuk", None), ("sofa", "köpek yatağı", None),
    ("sofa", "yatak başlığı", None), ("stool", "Bej Renkli Sandalye", "Sandalye"),
    ("nightstand", "KİTAPLIK veya raf birimi", "Kitaplık"), ("nightstand", "kitap rafı", "Kitaplık"),
    ("nightstand", "duvar rafı", None), ("nightstand", "Ahşap gardrop", "Dolap"), ("shelf", "gardırop", "Dolap"),
    ("desk", "ofis sandalyesi", None), ("nightstand", "bilgisayar kasası", None), ("cup", "sandalye", None),
])
def test_only_measured_renames_are_accepted(kind_type, answer, expected):
    kind = renamed_kind(kind_type, answer)
    assert (kind and kind.name) == expected
    types = {k.type for k in ANCHOR_KINDS}
    assert types >= CHECK_RENAMES.keys() | set().union(*CHECK_RENAMES.values())


def _answer(answers):
    """Etikete göre yanıtla. Listede olmayan öneri doğrulanır."""
    def respond(messages, **kwargs):
        text = messages[0]["content"][0]["text"]
        name = next((n for label, n in answers.items() if f'as "{label}"' in text), None)
        return json.dumps({"object": name or "doğru", "correct": name is None})
    return respond


def test_checked_name_replaces_the_wrong_kind(setup):
    setup.detections[:] = [
        Detection("couch", Box(100, 300, 600, 700), 0.85), Detection("couch", Box(650, 300, 950, 700), 0.6),
    ]
    setup.chat.side_effect = _answer({"sofa or couch": "yatak"})
    row, = setup.run()
    assert (row.type, row.name, row.renamed_from, row.detector_prompt) == ("bed", "Yatak", "Koltuk", "bed")
    assert (row.check, row.selected, row.seen_count, row.key) == ("ok", True, 1, "sofa-1")
    public, = setup.files.public(setup.files.load())["suggestions"]
    assert public["renamed_from"] == "Koltuk"


@pytest.mark.parametrize("known", ["öneri", "oda"])
def test_checked_name_never_adds_a_second_anchor_of_the_same_kind(setup, db_session, known):
    setup.detections[:] = [Detection("stool", Box(100, 100, 300, 400), 0.52)]
    if known == "öneri":
        setup.detections.append(Detection("chair", Box(500, 100, 800, 600), 0.39))
    else:
        room = Room(name="Oda")
        db_session.add(room)
        db_session.flush()
        db_session.add(Anchor(room_id=room.id, name="Koltuğum", detector_prompt="chair"))
        db_session.commit()
        draft = setup.files.load()
        draft.room_id = room.id
        setup.files.save(draft)
    setup.chat.side_effect = _answer({"stool or small side table": "bej renkli sandalye"})
    row = next(s for s in setup.run() if s.key == "stool-1")
    assert (row.type, row.name, row.check, row.selected, row.renamed_from) == ("stool", "Sehpa", "doubt", False, None)


def test_two_rejected_boxes_with_the_same_new_name_give_one_suggestion(setup):
    setup.detections[:] = [
        Detection("nightstand", Box(100, 100, 300, 400), 0.55), Detection("shelving unit", Box(500, 100, 800, 600), 0.45),
    ]
    setup.chat.side_effect = _answer({
        "nightstand, chest of drawers or small cabinet": "gardrop", "bookshelf or shelving unit": "ahşap gardırop",
    })
    rows = {s.key: (s.name, s.check) for s in setup.run()}
    assert rows == {"nightstand-1": ("Dolap", "ok"), "shelf-1": ("Kitaplık", "doubt")}

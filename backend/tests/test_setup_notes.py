"""Kurulum notunun doğrulama, geometri ve seçim kuralları. Ağ ve model gerekmez."""

import base64
import json
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from queue import SimpleQueue
from threading import Barrier, Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from PIL import Image

from app.config import get_settings
from app.drafts import Draft, DraftFiles, Photo, Sentence, Suggestion
from app.kinds import CHECK_LABELS
from app.models import Anchor, Room
from app.spatial import Box
from app.worker import discovery, notes, video, vlm
from app.worker.notes import Found, NoteObject, apply_objects, parse_objects, scaled_box, tight_region
from app.worker.vision import Detection

WATCH = NoteObject("Saatim", "watch", "siyah saat", "black watch on desk", ("watch", "wristwatch"),
                   False, "user", True)
PARSED = json.dumps([WATCH._asdict()])
VISIBLE = '{"visible": true, "photo": 1, "bbox_2d": [200, 250, 300, 375], "boxes": []}'
TIGHT = '{"bbox_2d": [250, 250, 750, 750]}'
NO = '{"visible": false}'


def test_strict_objects_skip_invalid_rows_and_bound_requests():
    row = WATCH._asdict()
    bad = [
        {"name": v} for v in ["a" * 61, " ", "?", "bir\niki", "ad\r", "ad\u2029", 2]
    ] + [{"search": v} for v in [
        [], ["a"], ["a" * 41], ["car,"], "watch", ["Türkçe"], [" " * 2], ["yüzük"], [False], ["abc!"], None,
    ]] + [{"look": " "}, {"phrase": None}, {"owner": "me"}, {"type": "clock"}, {"type": []},
          {"track": 1}, {"furniture": "false"}]
    rows = [None, 5, {}, *(row | edit for edit in bad), row]
    assert parse_objects(json.dumps(rows)) == [WATCH]
    other = WATCH._replace(type="other", search=("child's shoe", "shoe-2", "a" * 40), name="a" * 60)
    assert parse_objects(json.dumps([other._asdict()] * 25)) == [other] * 24
    assert not parse_objects("{}")


@pytest.mark.parametrize("search,expected", [
    (["Rubik’s  Cube", "cube"], ("rubik's cube", "cube")), (["car,", "KEY"], ("key",)),
    (["one", "two", "three", "four"], ("one", "two", "three")), (["cup", "Cup\n"], ("cup",)),
])
def test_search_words_are_cleaned_in_fenced_answer(search, expected):
    """Model "Rubik's cube" yazınca eşya atlanıyordu, kod bloğundaki yanıt da okunmuyordu."""
    text = json.dumps([WATCH._asdict() | {"search": search}])
    assert parse_objects(f"Yanıt:\n```json\n{text}\n```") == [WATCH._replace(search=expected)]


def test_tight_region_and_box_in_original_photo():
    region = tight_region(Box(30, 200, 130, 280), 600, 300)
    assert region == (0, 140, 190, 300)
    assert scaled_box(json.loads(TIGHT), region) == (47.5, 180, 142.5, 260)
    for coords in [None, [], [0, 0, 1], [1, 1, 0, 2], [1, 1, 2, 1], [False, 0, 5, 6], [-1, 0, 1, 2],
                   [0, 0, float("nan"), 1], [0, 0, 1, 1001], [0, 0, 1, "2"]]:
        assert scaled_box({"bbox_2d": coords}, region) is None


def suggestion(kind, category="item", **fields):
    return Suggestion(**{
        "key": kind + "-1", "category": category, "type": kind, "name": kind, "detector_prompt": kind,
        "photo_index": 0, "bbox": (100, 100, 200, 200), "confidence": .8, "selected": True, **fields,
    })


def hit(obj=WATCH, **fields):
    return Found(obj, 1, (10, 20, 110, 120), ())._replace(**fields)


def test_cross_photo_numbers_respect_category_and_confirmed_type_and_recompute_similar():
    rows = [suggestion("bed", "anchor"), suggestion("cup", check="ok"), suggestion("pen", check="doubt"),
            suggestion("mouse"), suggestion("phone")]
    obj = WATCH._replace(name="Ayakkabım", type="other", search=("shoe", "sneaker"))
    found = hit(obj, boxes=(1, 2, 3, 4, 400))
    result, missing = apply_objects(rows, [found], existing_items=((3, "Spor", "SNEAKER", 2), (5, "Kalem", "pen", 1)))
    new, *kept = result
    assert not missing and kept == [rows[0], rows[1], rows[4]]
    assert new.key == "pen-1" and new.type == "other" and new.bbox == found.bbox and new.photo_index == 1
    assert (new.name, new.detector_prompt, new.selected, new.note) == ("Ayakkabım", "shoe, sneaker", False, "mine")
    assert [item.id for item in new.similar_items] == [3] and rows[2].name == "pen"


def test_matching_is_order_independent_and_uses_original_boxes_only():
    rows = [suggestion("watch"), suggestion("pen")]
    first = hit(boxes=(2,))
    second = hit(WATCH._replace(type="pen", name="Kalemim"), photo_index=0, bbox=(100, 100, 150, 200))
    # Saat yalnızca ikinci kutuyu bildiriyor. Kalem iki kutuyla da tam 0,5 örtüşüyor.
    result = apply_objects(rows, [first, second])
    assert result == apply_objects(rows, [second, first])
    suggestions, missing = result
    assert not missing and len(suggestions) == 2
    assert {s.key for s in suggestions} == {"pen-1", "note-2"}
    assert {s.detector_prompt for s in suggestions} == {"wristwatch", "pen, pencil"}
    assert all(s.selected and s.note == "mine" for s in suggestions)


@pytest.mark.parametrize("check,selected,index", [(None, True, 0), ((True, "masa"), True, 1), ((False, "raf"), False, 0)])
def test_anchor_prioritizes_user_and_only_moves_when_confirmed(check, selected, index):
    old = suggestion("desk", "anchor")
    mine = hit(WATCH._replace(type="desk", name="Masam"), check=check)
    other = hit(mine.obj._replace(owner="other", name="Arkadaşımın masası"))
    result = apply_objects([old], [other, mine])
    assert result == apply_objects([old], [mine, other])
    (row,), missing = result
    assert (row.key, row.name, row.selected, row.photo_index) == (old.key, "Masam", selected, index)
    assert row.bbox == (mine.bbox if index else old.bbox) and missing == [other.obj.name]
    assert apply_objects([], [mine], ("TABLE",)) == ([], ["Masam"])


def test_ownership_skipping_duplicate_names_and_unsupported_objects():
    objects = [
        hit(WATCH._replace(owner="unknown", furniture=True)), hit(WATCH._replace(owner="other")),
        hit(WATCH._replace(type="bed", owner="other")), hit(WATCH._replace(type="desk", track=False)),
        hit(WATCH._replace(name="Kitabım", type="book")), hit(WATCH._replace(name="Puf", type="other", furniture=True)),
        hit(WATCH._replace(name="Uzun", type="other", search=("a" * 40, "b" * 40))),
    ]
    rows, missing = apply_objects([], objects)
    assert sorted(missing) == ["Kitabım", "Puf", "Uzun"]
    assert {row.name for row in rows} == {"Saatim", "Saatim 2", "Saatim 3", "Saatim 4"}
    assert {(s.category, s.note, s.selected) for s in rows} == {
        ("item", "mine", True), ("item", "other", False), ("anchor", "other", True), ("anchor", "skip", False),
    }


@pytest.fixture
def setup(db_session, monkeypatch):
    settings = get_settings()
    settings.vlm_provider, settings.setup_note_enabled = "openai_compat", True
    settings.cloud_vlm_model, settings.item_vlm_model = "ana", "eşya"
    settings.vlm_enabled, settings.vlm_budget_seconds = False, 0
    files = DraftFiles(settings.media_dir, "a" * 32)
    files.directory.mkdir(parents=True)
    photo = Photo(filename="b" * 32 + ".png", width=1000, height=800)
    Image.new("RGB", (1000, 800), "white").save(files.directory / photo.filename)
    files.save(Draft(photos=[photo], note='Benim "siyah saat" masada'))
    chat = Mock()
    monkeypatch.setattr(vlm.cloud_ai, "chat_completion", chat)
    monkeypatch.setattr(discovery, "SessionLocal", lambda: nullcontext(db_session))
    monkeypatch.setattr(discovery, "local_detector", nullcontext)
    detected = discovery.PhotoDetections(1000, 800, [])
    monkeypatch.setattr(discovery, "detect_photo", lambda *args: detected)

    def run():
        discovery.discover_room(files.id)
        draft = files.load()
        assert draft.status == "done" and draft.error is None
        return draft

    return SimpleNamespace(files=files, chat=chat, s=settings, run=run, detections=detected.detections)


def image(part):
    prefix, data = part["image_url"]["url"].split(",")
    assert prefix == "data:image/jpeg;base64"
    return Image.open(BytesIO(base64.b64decode(data)))


def test_note_after_check_and_rename_uses_main_then_item_service(setup, monkeypatch):
    setup.s.setup_check_enabled = True
    setup.detections.append(Detection("sofa", Box(200, 200, 300, 300), .9))
    renamed = Mock(wraps=discovery.use_checked_names)
    monkeypatch.setattr(discovery, "use_checked_names", renamed)
    budgets = []
    answers = iter(['{"object":"yatak","correct":false}', PARSED, NO, VISIBLE, TIGHT,
                    '{"object":"kutu","correct":false}',
                    VISIBLE, '{"bbox_2d": [0, 0, 500, 500]}', '{"object":"şişe","correct":false}'])

    def respond(messages, **kwargs):
        if kwargs["max_tokens"] == 2000:
            renamed.assert_called_once()
        budgets.append(vlm._budget.get())
        return next(answers)

    setup.chat.side_effect = respond
    draft = setup.run()
    watch, bed = draft.suggestions
    assert bed.type == "bed" and bed.renamed_from == "Koltuk"
    assert (watch.name, watch.note, watch.check, watch.selected) == ("Saatim", "mine", "doubt", False)
    assert watch.bbox == (195, 195, 305, 305)
    assert not draft.note_failed and not draft.note_missing
    assert budgets[0] is not budgets[1] and all(b is budgets[1] for b in budgets[1:])
    calls = setup.chat.call_args_list
    assert [(c.kwargs["model"], c.kwargs["max_tokens"]) for c in calls] == [
        ("eşya", 200), ("ana", 2000), ("ana", 300), ("ana", 300), ("ana", 150), ("eşya", 200),
        ("eşya", 300), ("ana", 150), ("eşya", 200)]  # denetim reddedince yeri eşya modeli gösterir
    assert all(c.kwargs["temperature"] == 0 and 0 < c.kwargs["timeout"] <= 60 for c in calls)
    _, parse, find, retry, tight, check, second, *_ = [c.args[0][0]["content"] for c in calls]
    assert second == find and watch.check_object == "kutu"  # iki bakış da reddedildiyse ilki kalır
    labels = "; ".join(f"{k} = {v}" for k, v in CHECK_LABELS.items())
    assert parse == notes.PARSE % (json.dumps(draft.note, ensure_ascii=False), labels)
    assert find == retry and find[-1]["text"] == notes.FIND % (WATCH.phrase, WATCH.look, "watch, wristwatch")
    assert find[0] == {"type": "text", "text": "Photo 1:"}
    with image(find[1]) as frame:
        assert frame.size == (1024, 819) and frame.format == "JPEG"
        assert frame.getpixel((206, 275))[1] < 90
        assert frame.getpixel((207, 212))[1] < 90
    assert tight[1]["text"] == notes.TIGHT % ("watch", WATCH.look)
    with image(tight[0]) as piece:
        assert piece.size == (896, 896) and piece.getextrema() == ((255, 255),) * 3
    assert CHECK_LABELS["watch"] in check[0]["text"]


def test_no_detections_video_uses_all_frames_and_other_label(setup, monkeypatch):
    setup.s.setup_check_enabled = True
    video = "c" * 32 + ".mp4"
    (setup.files.directory / video).write_bytes(b"video")
    setup.files.save(Draft(video=video, note="Ayakkabım"))
    frames = [Image.new("RGB", (1000, 800), color) for color in ("blue", "white")]
    monkeypatch.setattr(discovery, "extract_keyframes", Mock(return_value=frames))
    other = WATCH._replace(type="other", name="Ayakkabım", search=("shoe", "sneaker"))
    setup.chat.side_effect = [json.dumps([other._asdict()]), VISIBLE.replace('"photo": 1', '"photo": 2'),
                              TIGHT, '{"object":"ayakkabı","correct":true}']
    row, = setup.run().suggestions
    assert row.photo_index == 1 and row.selected and row.detector_prompt == "shoe, sneaker"
    _, find, _, check = [c.args[0][0]["content"] for c in setup.chat.call_args_list]
    assert [part["text"] for part in find[:-1:2]] == ["Photo 1:", "Photo 2:"]
    with image(find[1]) as first, image(find[3]) as second:
        assert first.getpixel((20, 20))[0] < 10 and second.getpixel((20, 20))[0] > 250
    assert "shoe or sneaker" in check[0]["text"]


@pytest.mark.parametrize("replies", [
    [NO, NO], [VISIBLE, "bozuk"], [VISIBLE, '{"bbox_2d":null}'], [VISIBLE, '{"bbox_2d":[0,0,35,900]}'],
])
def test_missing_and_unsupported_objects_do_not_fail_note(setup, replies):
    setup.s.item_vlm_model = ""  # ayrı eşya modeli yoksa tek bakış yapılır
    book = WATCH._replace(name="Kitabım", type="book")
    setup.chat.side_effect = [json.dumps([book._asdict(), WATCH._asdict()]), *replies]
    draft = setup.run()
    assert not draft.note_failed and draft.note_missing == ["Kitabım", "Saatim"] and not draft.suggestions
    assert setup.chat.call_count == 3


@pytest.mark.parametrize("replies", [
    ["[{}]"], ["bozuk"], [PARSED, '{"visible":true,"photo":true}'], [PARSED, VISIBLE, RuntimeError("gizli")],
])
def test_failure_preserves_original_draft(setup, caplog, replies):
    setup.detections.append(Detection("cup", Box(200, 200, 300, 300), .9))
    setup.chat.side_effect = replies
    draft = setup.run()
    row, = draft.suggestions
    assert draft.note_failed and not draft.note_missing and row.note is None and row.selected
    assert row.name == "Bardak" and "gizli" not in caplog.text and draft.note not in caplog.text


def test_one_failed_search_or_check_keeps_other_objects(setup):
    setup.s.setup_check_enabled = True
    cup = WATCH._replace(name="Kupam", type="cup", look="white mug", search=("mug",))

    def respond(messages, **kwargs):
        prompt = str(messages[0]["content"])
        if kwargs["max_tokens"] == 2000:
            return json.dumps([WATCH._asdict(), cup._asdict()])
        if kwargs["max_tokens"] == 200:
            raise httpx.ConnectTimeout("denetim yanıt vermedi")
        if "white mug" in prompt:
            return "bozuk"
        return VISIBLE if kwargs["max_tokens"] == 300 else TIGHT

    setup.chat.side_effect = respond
    draft = setup.run()
    row, = draft.suggestions
    assert (row.name, row.check, row.selected) == ("Saatim", None, True)
    assert draft.note_missing == ["Kupam"] and not draft.note_failed


def test_worker_rechecks_setting_before_sending_note(setup):
    setup.s.vlm_provider = "ollama"
    assert setup.run().note_failed
    setup.chat.assert_not_called()


def test_shared_budget_and_six_parallel_objects(setup):
    setup.s.item_vlm_model = ""
    lock, barrier = Lock(), Barrier(6, timeout=5)
    budgets = []
    active = peak = 0

    def respond(messages, **kwargs):
        nonlocal active, peak
        with lock:
            budgets.append(vlm._budget.get())
            index = len(budgets)
            if index == 1:
                return json.dumps([WATCH._replace(name=str(i))._asdict() for i in range(7)])
            active += 1
            peak = max(peak, active)
        if index <= 7:
            barrier.wait()
        with lock:
            active -= 1
        return NO

    setup.chat.side_effect = respond
    draft = setup.run()
    assert draft.note_missing == list("0123456") and len(budgets) == 15
    assert peak == 6 and budgets[0].seconds == 60 and all(b is budgets[0] for b in budgets)


def test_deadline_stops_retry(setup, monkeypatch):
    clock, waiting = SimpleNamespace(now=0), Event()
    monkeypatch.setattr(vlm, "time", SimpleNamespace(monotonic=lambda: clock.now))

    class Finished(SimpleQueue):
        def get(self, timeout):
            waiting.set()  # kalan süre hesaplandı
            return super().get(timeout=timeout)

    monkeypatch.setattr(vlm, "SimpleQueue", Finished)

    def respond(messages, **kwargs):
        if kwargs["max_tokens"] == 2000:
            clock.now = 45
            return PARSED
        # Saat, ana iş parçacığı beklemeye geçmeden ilerlerse nesne hata yerine "bulunamadı" sayılıyordu.
        assert waiting.wait(5)
        clock.now = 61
        return NO

    setup.chat.side_effect = respond
    assert setup.run().note_failed
    assert [c.kwargs["timeout"] for c in setup.chat.call_args_list] == [60, 15]


def test_cancel_stops_retry_and_does_not_restore_draft(setup):
    def respond(messages, **kwargs):
        if kwargs["max_tokens"] == 2000:
            return PARSED
        setup.files.discard()
        return NO

    setup.chat.side_effect = respond
    discovery.discover_room(setup.files.id)
    assert setup.chat.call_count == 2 and not setup.files.directory.exists()


def test_rq_timeout_escapes_worker_thread(setup):
    error = vlm.JobTimeoutException("süre doldu")
    setup.chat.side_effect = [PARSED, VISIBLE, error]
    with pytest.raises(vlm.JobTimeoutException) as raised:
        setup.run()
    assert raised.value is error and setup.files.load().status == "failed"


def test_only_unmatched_note_item_clears_same_type_selection():
    rows = [suggestion("watch"), suggestion("watch"), suggestion("cup")]
    rows[1].key = "watch-2"
    added, _ = apply_objects(rows, [hit()])
    assert [s.selected for s in added] == [True, False, False, True]
    matched, _ = apply_objects(rows, [hit(boxes=(2,))])
    assert len(matched) == 3 and all(s.selected for s in matched + rows)


def test_speech_sentence_numbers_and_shared_limit():
    row = WATCH._asdict()
    rows = [row | {"sentence": n} for n in (0, 3, True, 1.0, "2", None, 2)] + [row]
    assert parse_objects(json.dumps(rows), 2) == [WATCH._replace(sentence=2)]


def test_speech_windows_select_sharpest_by_group_prefer_key_and_keep_boundaries():
    sentence = Sentence(start=2.4, end=3.4, text="Saatim")
    frames = [notes.Frame(i, Path("kare"), t, score, key) for i, (t, score, key) in enumerate([
        (.79, 500, True), (.8, 10, False), (2, 4, True), (2.25, 16, False),
        (2.5, 3, True), (2.75, 8, False), (3, 9, False), (3.25, 8, False),
        (3.5, 4, False), (3.75, 5, False), (4, 8, False), (5.2, 16, False), (5.21, 500, True),
    ])]
    assert [f.time for f in notes.select_speech_frames(frames, sentence)] == [2, 3, 3.25, 4]
    assert [f.time for f in notes.select_speech_frames(frames, sentence, True)] == [2, 2.25, 3, 3.75, 4, 5.2]
    assert not notes.select_speech_frames(frames[:2], sentence)


@pytest.fixture
def spoken(setup, monkeypatch):
    filename = "c" * 32 + ".mp4"
    (setup.files.directory / filename).write_bytes(b"video")
    setup.files.save(Draft(video=filename, use_speech=True))
    setup.s.video_max_candidates, setup.s.video_sample_fps = 10, 2
    setup.folders = []
    setup.transcribe = Mock(return_value=[Sentence(start=0, end=.4, text="Odam."),
                                          Sentence(start=2.4, end=2.65, text="Bu siyah saat.")])
    monkeypatch.setattr(discovery, "transcribe_sentences", setup.transcribe)

    def run(cmd, **kwargs):
        # Video tek kez açılır. Konuşma kareleri yalnızca konuşma kullanılacaksa çıkarılır.
        outputs = [cmd[i:i + 7] for i in range(4, len(cmd), 7)]
        speaking = setup.files.load().use_speech and setup.s.setup_note_active
        assert [(out[1], int(out[3])) for out in outputs] == [("fps=2", 10), ("fps=4", 20)][:1 + speaking]
        setup.folders.append(Path(cmd[-1]).parent.parent)
        for out in outputs:
            count = int(out[3])
            for i in range(count):
                color = "blue" if count == 20 and i == 10 else "white"
                Image.new("RGB", (400, 320), color).save(Path(out[-1]).with_name(f"frame_{i+1:04d}.jpg"))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(video.subprocess, "run", run)
    monkeypatch.setattr(video, "select_keyframes", lambda *args, **kwargs: [0, 4])
    setup.parsed = json.dumps([WATCH._asdict() | {"sentence": 2}])
    return setup


def test_speech_uses_candidate_time_and_numbered_red_boxes_before_wider_retry(spoken, monkeypatch):
    def detect(*args):
        spoken.transcribe.assert_called_once_with(spoken.files.file("c" * 32 + ".mp4"), 5)
        return discovery.PhotoDetections(400, 320, [Detection("cup", Box(80, 80, 160, 160), .9)])

    monkeypatch.setattr(discovery, "detect_photo", detect)
    spoken.s.item_vlm_model = ""
    spoken.chat.side_effect = [spoken.parsed, NO, NO]
    draft = spoken.run()
    assert not draft.speech_failed and draft.note_missing == ["Saatim"]
    assert len(spoken.folders) == 1 and not spoken.folders[0].exists()
    calls = spoken.chat.call_args_list
    assert [c.kwargs["max_tokens"] for c in calls] == [3500, 300, 300]
    parse, find, retry = [c.args[0][0]["content"] for c in calls]
    labels = "; ".join(f"{k} = {v}" for k, v in CHECK_LABELS.items())
    assert parse == notes.SPEECH_PARSE % ("1. Odam.\n2. Bu siyah saat.", labels)
    assert find[-1]["text"] == retry[-1]["text"] == notes.SPEECH_FIND % (
        "Bu siyah saat.", WATCH.phrase, WATCH.look, "watch, wristwatch")
    assert len(find[1::2]) == 4 and len(retry[1::2]) == 6
    for part in find[1::2] + retry[1::2]:
        with image(part) as frame:
            assert frame.crop((0, 0, 45, 45)).convert("L").getextrema() == (0, 255)
    with image(find[3]) as blue:
        assert blue.getpixel((80, 80))[0] < 10


def test_speech_shares_frame_and_saves_unmarked_jpeg_once(spoken):
    cup = WATCH._replace(name="Kupam", type="cup", sentence=2)
    rows = [WATCH._replace(sentence=2)._asdict(), cup._asdict()]

    def reply(messages, **kwargs):
        return {3500: json.dumps(rows), 300: VISIBLE.replace('"photo": 1', '"photo": 2'), 150: TIGHT}[kwargs["max_tokens"]]

    spoken.chat.side_effect = reply
    draft = spoken.run()
    assert len(draft.photos) == 3 and len(draft.suggestions) == 2 and not draft.note_missing
    assert all(s.photo_index == 2 and s.selected for s in draft.suggestions)
    assert not any(p.exists() for p in spoken.folders)
    with Image.open(spoken.files.file(draft.photos[2].filename)) as saved:
        assert saved.size == (400, 320) and saved.format == "JPEG" and saved.getpixel((2, 2))[2] > 245


def test_speech_reuses_keyframe_and_ignores_box_outside_window(spoken):
    spoken.detections.append(Detection("cup", Box(200, 200, 300, 300), .9))
    spoken.chat.side_effect = [spoken.parsed, VISIBLE.replace("[]", "[1]"), TIGHT]
    draft = spoken.run()
    assert len(draft.photos) == 2
    assert [(s.type, s.photo_index) for s in draft.suggestions] == [("watch", 1), ("cup", 0)]


def test_written_objects_take_priority_and_share_speech_budget(spoken):
    spoken.s.item_vlm_model = ""
    draft = spoken.files.load()
    draft.note = "Saatlerim"
    spoken.files.save(draft)
    speech_rows = [WATCH._replace(name=name, sentence=2)._asdict() for name in ("Bir", "İki")]
    spoken.chat.side_effect = [json.dumps([WATCH._replace(name=f"Saat {i:02}")._asdict() for i in range(23)]), json.dumps(speech_rows), *([NO] * 48)]
    draft = spoken.run()
    assert draft.note_missing == ["Bir"] + [f"Saat {i:02}" for i in range(23)]
    assert spoken.chat.call_count == 50


@pytest.mark.parametrize("error", [None, RuntimeError("özel metin")])
def test_silence_or_whisper_error_preserves_written_note(spoken, error, caplog):
    draft = spoken.files.load()
    draft.note = "Saatim"
    spoken.files.save(draft)
    spoken.transcribe.side_effect = error
    spoken.transcribe.return_value = []
    spoken.chat.side_effect = [PARSED, VISIBLE, TIGHT]
    draft = spoken.run()
    assert draft.speech_failed == bool(error) and not draft.speech
    assert len(spoken.folders) == 1 and draft.suggestions[0].name == "Saatim"
    assert "özel metin" not in caplog.text


def test_whisper_timeout_propagates_before_detector(spoken, monkeypatch):
    spoken.transcribe.side_effect = vlm.JobTimeoutException("süre")
    detector = Mock()
    monkeypatch.setattr(discovery, "local_detector", detector)
    with pytest.raises(vlm.JobTimeoutException):
        spoken.run()
    detector.assert_not_called()
    assert spoken.files.load().status == "failed"


@pytest.mark.parametrize("enabled,requested", [(True, False), (False, True)])
def test_worker_needs_both_note_permission_and_speech_opt_in(spoken, enabled, requested):
    draft = spoken.files.load()
    draft.use_speech = requested
    spoken.s.setup_note_enabled = enabled
    spoken.files.save(draft)
    assert not spoken.run().speech
    spoken.transcribe.assert_not_called()
    spoken.chat.assert_not_called()


@pytest.mark.parametrize("answer,failed", [("[]", False), ("bozuk", True)])
def test_background_talk_is_not_reported_as_failure(spoken, answer, failed):
    """Anlatım yoksa Whisper arkadaki sohbeti yazar. Not yazmamış kullanıcıya "notunu işleyemedim" denmesin."""
    spoken.chat.side_effect = [answer]
    draft = spoken.run()
    assert draft.speech and draft.note_failed == failed and not draft.note_missing


@pytest.mark.parametrize("search,place", [
    (("room", "bedroom"), True), (("living room",), True), (("bedroom",), True), (("kitchen corner", "kitchen"), True),
    (("side", "area"), True), (("balcony",), True), (("wall",), True),
    (("wall clock", "clock"), False), (("floor lamp",), False), (("rug", "carpet"), False),
    (("wall outlet", "socket"), False), (("cube", "side"), False),
])
def test_places_are_not_items(search, place):
    """Gerçek videoda "burası odamız" sözü komodinin üstünde duran bir eşya olarak kaydedilmişti."""
    assert WATCH._replace(type="other", search=search).is_place == place


def test_known_kind_is_never_a_place():
    assert not WATCH._replace(type="desk", search=("side", "table")).is_place


def test_note_with_only_a_place_is_neither_missing_nor_failed(setup):
    room = WATCH._replace(name="Odamız", type="other", search=("room",))
    setup.chat.side_effect = [json.dumps([room._asdict()])]
    draft = setup.run()
    assert not draft.note_failed and not draft.note_missing and not draft.suggestions
    assert setup.chat.call_count == 1


def test_twin_beds_in_note_produce_two_suggestions_and_match_detector_box():
    settings = get_settings()
    settings.vlm_provider = "openai_compat"
    settings.twin_anchors_enabled = True
    old = suggestion("bed", "anchor", photo_index=0, bbox=(500, 100, 800, 400), seen_count=2)
    mine_obj = WATCH._replace(name="Yatağım", type="bed", search=("bed",), furniture=True, owner="user")
    other_obj = mine_obj._replace(name="Arkadaşımın yatağı", owner="other")

    # Dedektörün tek kutusu IoU ile arkadaşın yatağını tutuyorsa ona verilir; kullanıcınınki ayrı öneri olur.
    mine = hit(mine_obj, photo_index=0, bbox=(50, 100, 350, 400))
    other = hit(other_obj, photo_index=0, bbox=(510, 110, 790, 390))
    rows, missing = apply_objects([old], [other, mine])
    assert rows == apply_objects([old], [mine, other])[0] and not missing
    assert [(r.key, r.name, r.photo_index, r.bbox, r.selected, r.seen_count) for r in rows] == [
        ("note-1", "Yatağım", 0, (50, 100, 350, 400), True, 1),
        ("bed-1", "Arkadaşımın yatağı", 0, (500, 100, 800, 400), True, 1),
    ]

    # Farklı karede yalnızca kutu numarası tutuyorsa yine tutan nesneye verilir.
    mine_f1 = mine._replace(photo_index=1)
    other_f1 = other._replace(photo_index=1, boxes=(1,))
    rows, missing = apply_objects([old], [mine_f1, other_f1])
    assert not missing and [r.key for r in rows] == ["note-1", "bed-1"]
    assert (rows[0].photo_index, rows[0].bbox) == (1, (50, 100, 350, 400))

    # İkisinde de IoU veya kutu numarası tutmuyorsa kullanıcınınkine verilir, ikisi de kendi kare ve kutusunu korur.
    rows, missing = apply_objects([old], [other_f1._replace(boxes=()), mine_f1])
    assert not missing
    assert [(r.key, r.name, r.photo_index, r.bbox) for r in rows] == [
        ("bed-1", "Yatağım", 1, (50, 100, 350, 400)),
        ("note-2", "Arkadaşımın yatağı", 1, (510, 110, 790, 390)),
    ]

    # Denetimin reddettiği ikinci mobilya yine önerilir ama seçili gelmez.
    rows, missing = apply_objects([old], [mine, other._replace(check=(False, "koltuk"))])
    assert not missing and (rows[1].check, rows[1].selected) == ("doubt", False)


def test_twin_anchors_enforce_disabled_same_box_limit_photo_and_kind_rules():
    settings = get_settings()
    mine_obj = WATCH._replace(name="Yatağım", type="bed", search=("bed",), furniture=True, owner="user")
    other_obj = mine_obj._replace(name="Arkadaşımın yatağı", owner="other")
    third_obj = mine_obj._replace(name="Üçüncü yatak", owner="other")
    mine = hit(mine_obj, photo_index=0, bbox=(50, 100, 350, 400))
    other = hit(other_obj, photo_index=0, bbox=(500, 100, 800, 400))
    third = hit(third_obj, photo_index=1, bbox=(100, 100, 400, 400))

    # Kapalıyken ikinci yatak eksiklere gider.
    settings.vlm_provider, settings.twin_anchors_enabled = "openai_compat", False
    rows, missing = apply_objects([], [mine, other])
    assert [r.name for r in rows] == ["Yatağım"] and missing == ["Arkadaşımın yatağı"]

    settings.vlm_provider, settings.twin_anchors_enabled = "ollama", True
    rows, missing = apply_objects([], [mine, other])
    assert [r.name for r in rows] == ["Yatağım"] and missing == ["Arkadaşımın yatağı"]

    # Açıkken aynı karede IoU >= SAME_OBJECT_IOU olan iki nesne tek mobilyadır.
    settings.vlm_provider, settings.twin_anchors_enabled = "openai_compat", True
    overlapping = hit(other_obj, photo_index=0, bbox=(60, 110, 340, 390))
    rows, missing = apply_objects([], [mine, overlapping])
    assert [r.name for r in rows] == ["Yatağım"] and missing == ["Arkadaşımın yatağı"]

    # Aynı sahibin ikinci yatağı aynı yatak sayılır, eksik diye de yazılmaz.
    rows, missing = apply_objects([], [mine, other, third])
    assert [r.name for r in rows] == ["Yatağım", "Arkadaşımın yatağı"] and not missing
    masa = hit(mine_obj._replace(name="Yatak", owner="unknown"), photo_index=2, bbox=(100, 100, 400, 400), check=(True, "yatak"))
    rows, missing = apply_objects([], [masa, mine._replace(check=(True, "yatak")), other])
    assert [r.name for r in rows] == ["Yatağım", "Arkadaşımın yatağı"] and not missing
    # Kullanıcınınki yanlış yerde bulunduysa aynı türün onaylanan sözü kullanılır.
    rows, _ = apply_objects([], [mine._replace(check=(False, "su şişesi")), masa, other])
    assert [(r.name, r.photo_index) for r in rows] == [("Yatak", 2), ("Arkadaşımın yatağı", 0)]

    # Kayıtlı yatak fotoğrafsızsa ikincisi eklenemez; fotoğraflıysa yalnızca bir tane daha eklenir.
    assert apply_objects([], [mine], (("bed", False),)) == ([], ["Yatağım"])
    rows, missing = apply_objects([], [mine, other], (("bed", True),))
    assert [r.name for r in rows] == ["Yatağım"] and missing == ["Arkadaşımın yatağı"]

    # Kitaplık ve TV ünitesinde ikinci öneri açılmaz.
    for kind, search in (("shelf", "bookshelf"), ("tvstand", "tv stand")):
        first = hit(mine_obj._replace(name="Bir", type=kind, search=(search,)), photo_index=0, bbox=(10, 10, 200, 200))
        second = hit(other_obj._replace(name="İki", type=kind, search=(search,)), photo_index=0, bbox=(400, 10, 600, 200))
        rows, missing = apply_objects([], [first, second])
        assert [r.name for r in rows] == ["Bir"] and missing == ["İki"]


def test_discover_room_uses_existing_anchor_photo_only_for_notes(setup, db_session):
    setup.s.twin_anchors_enabled = True
    room = Room(name="Yurt")
    db_session.add(room)
    db_session.flush()
    bed = Anchor(room_id=room.id, name="Yatağım", detector_prompt="bed", image_path=None)
    db_session.add(bed)
    db_session.commit()

    setup.detections.append(Detection("bed", Box(100, 100, 400, 400), .9))
    other = WATCH._replace(name="Arkadaşımın yatağı", type="bed", search=("bed",), furniture=True, owner="other")
    photo = setup.files.load().photos[0]

    # Kayıtlı yatağın fotoğrafı yokken nottaki ikinci yatak eksiklere gider.
    setup.files.save(Draft(room_id=room.id, room_name=room.name, photos=[photo], note="Arkadaşımın yatağı"))
    setup.chat.side_effect = [json.dumps([other._asdict()]), VISIBLE, TIGHT]
    draft = setup.run()
    assert not draft.suggestions and draft.note_missing == ["Arkadaşımın yatağı"]

    # Kayıtlı yatağın fotoğrafı varken notsuz kurulumda önerilmez, notlu kurulumda ayrı öneri olur.
    bed.image_path = "anchors/yatak.jpg"
    db_session.commit()
    setup.files.save(Draft(room_id=room.id, room_name=room.name, photos=[photo]))
    assert not setup.run().suggestions

    setup.files.save(Draft(room_id=room.id, room_name=room.name, photos=[photo], note="Arkadaşımın yatağı"))
    setup.chat.side_effect = [json.dumps([other._asdict()]), VISIBLE, TIGHT]
    draft = setup.run()
    assert not draft.note_missing and [s.name for s in draft.suggestions] == ["Arkadaşımın yatağı"]


def test_repeated_mentions_are_one_object_and_use_first_confirmed_moment(spoken):
    """"Masam" iki kez söylenince iki masa önerilmişti ve arkadaşın masasına yer kalmamıştı."""
    spoken.s.setup_check_enabled = True
    rows = [WATCH._replace(name=name, sentence=n)._asdict() for name, n in (("Saatim", 1), ("saatim ", 2))]
    checks = iter(['{"object":"şişe","correct":false}', '{"object":"saat","correct":true}'])

    def respond(messages, **kwargs):
        tokens = kwargs["max_tokens"]
        return json.dumps(rows) if tokens == 3500 else next(checks) if tokens == 200 else VISIBLE if tokens == 300 else TIGHT

    spoken.chat.side_effect = respond
    draft = spoken.run()
    row, = [s for s in draft.suggestions if s.note]
    assert (row.name, row.check, row.selected) == ("Saatim", "ok", True) and not draft.note_missing
    assert [c.kwargs["max_tokens"] for c in spoken.chat.call_args_list].count(300) == 2


def test_same_name_with_different_kind_stays_separate():
    bed = WATCH._replace(type="bed", name="Eski")
    assert notes.group_mentions([bed, WATCH, bed._replace(name="ESKİ"), WATCH._replace(name="Kol saatim")]) == [
        [bed, bed._replace(name="ESKİ")], [WATCH], [WATCH._replace(name="Kol saatim")]]


def answers(setup, **replies):
    """`ana_300` gibi anahtarlarla modele ve yanıt sınırına göre sıradaki cevap. Fazladan istek hata verir."""
    replies = {key: iter(rows) for key, rows in replies.items()}

    def respond(messages, **kwargs):
        if kwargs["max_tokens"] == 2000:
            return PARSED
        answer = next(replies[f"{kwargs['model']}_{kwargs['max_tokens']}"])
        if isinstance(answer, Exception):
            raise answer
        return answer

    setup.chat.side_effect = respond
    return setup.run()


EMPTY = '{"bbox_2d": null}'
CORNER = '{"visible": true, "photo": 1, "bbox_2d": [800, 800, 900, 900], "boxes": []}'


@pytest.mark.parametrize("first, tight", [
    ([CORNER], [EMPTY, TIGHT]), ([NO, NO], [TIGHT]), (["bozuk"], [TIGHT]), ([httpx.ConnectTimeout("süre")], [TIGHT]),
])
def test_second_look_uses_place_shown_by_item_model(setup, first, tight):
    """Ana model iPhone kutusunu tanıyıp masanın öbür ucunu göstermişti, yakın kesitte kutu olmadığı için kaybolmuştu."""
    draft = answers(setup, ana_300=first, ana_150=tight, eşya_300=[VISIBLE])
    row, = draft.suggestions
    assert (row.name, row.bbox, row.selected) == ("Saatim", (195, 195, 305, 305), True)
    assert not draft.note_missing and not draft.note_failed


def test_second_look_replaces_rejected_box(setup):
    setup.s.setup_check_enabled = True
    draft = answers(setup, ana_300=[CORNER], ana_150=[TIGHT, TIGHT], eşya_300=[VISIBLE],
                    eşya_200=['{"object":"şişe","correct":false}', '{"object":"saat","correct":true}'])
    row, = draft.suggestions
    assert (row.check, row.check_object, row.selected, row.bbox) == ("ok", "saat", True, (195, 195, 305, 305))


@pytest.mark.parametrize("prompt, verdict, used", [
    ("wristwatch", None, True), ("wristwatch", "true", True), ("wristwatch", "false", False), ("cup", None, False),
])
def test_detector_box_named_by_model_is_last_resort(setup, prompt, verdict, used):
    setup.detections.append(Detection(prompt, Box(200, 200, 300, 300), .9))
    setup.s.setup_check_enabled = verdict is not None
    checks = [f'{{"object":"nesne","correct":{verdict}}}'] if verdict else []
    named = CORNER.replace("[]", "[1]")
    draft = answers(setup, ana_300=[named], ana_150=[EMPTY, EMPTY], eşya_300=[named], eşya_200=checks)
    row, = draft.suggestions
    assert row.bbox == (200, 200, 300, 300) and draft.note_missing == ([] if used else ["Saatim"])
    assert (row.note, row.name == "Saatim") == (("mine", True) if used else (None, False))


def test_two_boxes_of_same_kind_are_ambiguous(setup):
    for x in (200, 600):
        setup.detections.append(Detection("wristwatch", Box(x, 200, x + 100, 300), .9))
    named = CORNER.replace("[]", "[1, 2]")
    draft = answers(setup, ana_300=[named], ana_150=[EMPTY, EMPTY], eşya_300=[named])
    assert draft.note_missing == ["Saatim"]


@pytest.mark.parametrize("error", [httpx.ConnectTimeout("süre"), RuntimeError("özel metin")])
def test_failed_second_look_keeps_first_answer(setup, error, caplog):
    draft = answers(setup, ana_300=[NO, NO], eşya_300=[error])
    assert draft.note_missing == ["Saatim"] and not draft.note_failed and "özel metin" not in caplog.text


def test_job_timeout_in_second_look_is_not_swallowed(setup):
    with pytest.raises(vlm.JobTimeoutException):
        answers(setup, ana_300=[NO, NO], eşya_300=[vlm.JobTimeoutException("süre")])


def test_every_mention_is_tried_with_main_model_first(spoken):
    rows = [WATCH._replace(sentence=n)._asdict() for n in (1, 2)]
    replies = iter([json.dumps(rows), NO, NO, VISIBLE, TIGHT])
    spoken.chat.side_effect = lambda *args, **kwargs: next(replies)
    draft = spoken.run()
    assert not draft.note_missing and [s.name for s in draft.suggestions] == ["Saatim"]
    assert {c.kwargs["model"] for c in spoken.chat.call_args_list} == {"ana"}


@pytest.mark.parametrize("answer, name", [
    ("ceviz形装饰容器", "ceviz"), ("Yüzük kutusu, ığşçöü İ2", "Yüzük kutusu, ığşçöü İ2"), ("saat часы", "saat"),
])
def test_checked_name_keeps_only_latin_letters(setup, answer, name):
    setup.s.setup_check_enabled = True
    draft = answers(setup, ana_300=[VISIBLE], ana_150=[TIGHT],
                    eşya_200=[json.dumps({"object": answer, "correct": True}, ensure_ascii=False)])
    assert draft.suggestions[0].check_object == name


def test_checked_name_without_latin_letters_is_asked_to_main_model(setup):
    setup.s.setup_check_enabled = True
    draft = answers(setup, ana_300=[VISIBLE], ana_150=[TIGHT], eşya_200=['{"object":"容器","correct":false}'],
                    ana_200=['{"object":"saat","correct":true}'])
    assert (draft.suggestions[0].check, draft.suggestions[0].check_object) == ("ok", "saat")


def test_frame_is_opened_once_and_drawing_does_not_leak(tmp_path, monkeypatch):
    """4K kareler her nesne için baştan açılınca ilk altı arama 10 saniye bekliyordu."""
    path = tmp_path / "kare.png"
    Image.new("RGB", (2000, 1000), "white").save(path)
    opened = Mock(wraps=notes.open_media_image)
    monkeypatch.setattr(notes, "open_media_image", opened)
    row = Suggestion(key="cup-1", category="item", type="cup", name="Bardak", detector_prompt="cup", photo_index=0,
                     bbox=(200, 200, 1800, 800), confidence=.9, selected=True)
    frames = [notes.Frame(0, path)]
    drawn, plain = notes._photos(frames, [row], numbered=True), notes._photos(frames, [])
    with image(drawn[1]) as first, image(plain[1]) as second:
        assert first.size == second.size == (1024, 512)
        assert first.convert("L").getextrema()[0] < 60 and second.convert("L").getextrema() == (255, 255)
    opened.assert_called_once_with(path)

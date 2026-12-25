"""Aynı türden iki mobilyayı taramada ayırt etme. Bulut yanıtları sahtedir."""

import base64
import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from app.config import Settings
from app.models import Anchor, Relation, Sighting
from app.spatial import Box
from app.worker import pipeline, twins, vlm
from app.worker.twins import Candidate, agreed, candidate_boxes, drop_conflicts, read_batch, read_single, resolve_twins
from app.worker.vision import Detection, JobTimeoutException

LEFT, RIGHT = Box(0, 40, 80, 100), Box(110, 40, 190, 100)


def bed(box, conf=.9, prompt="bed"):
    return Detection(prompt, box, conf)


def test_overlapping_boxes_are_asked_once_with_most_confident_first():
    dets = [bed(LEFT, .5), bed(RIGHT, .8), bed(Box(2, 41, 80, 100), .7), bed(LEFT, .99, "desk")]
    assert candidate_boxes(3, dets, ["bed"]) == [
        Candidate(3, (1,), RIGHT), Candidate(3, (2, 0), Box(2, 41, 80, 100))]


def test_only_matching_answers_with_swapped_order_are_accepted():
    # Tek soruda A ve B yer değiştirir: aynı mobilyayı gösteren cevaplar farklı harflerdir.
    assert agreed(["A", "B", "A", None, "B"], ["B", "A", "A", "B", None]) == [0, 1, None, None, None]


def test_answers_are_read_strictly():
    assert read_batch('```json\n{"1": "A", "2": "unsure", "4": "B"}\n```', 4) == ["A", None, None, "B"]
    assert read_batch("[1]", 2) == [None, None]
    assert (read_single('{"choice": "B"}'), read_single('{"choice": "unsure"}'), read_single('{"bed": "A"}')) == ("B", None, None)


def test_two_separate_boxes_in_one_frame_cannot_be_same_furniture():
    apart = [Candidate(0, (0,), LEFT), Candidate(0, (1,), RIGHT), Candidate(1, (0,), RIGHT)]
    assert drop_conflicts(apart, [0, 0, 0]) == [None, None, 0]
    assert drop_conflicts(apart, [0, 1, 1]) == [0, 1, 1]
    parts = [Candidate(0, (0,), LEFT), Candidate(0, (1,), Box(10, 60, 50, 100))]
    assert drop_conflicts(parts, [1, 1]) == [1, 1]


@pytest.fixture
def cloud(tmp_path, monkeypatch):
    (tmp_path / "anchors").mkdir()
    settings = Settings(_env_file=None, media_dir=str(tmp_path), vlm_provider="openai_compat", cloud_api_key="x",
                        cloud_vlm_model="ana", twin_anchors_enabled=True)
    pair = []
    for i, color in ((7, "blue"), (4, "green")):
        path = tmp_path / "anchors" / f"{i}.jpg"
        Image.new("RGB", (400, 200), color).save(path)
        pair.append(Anchor(id=i, name=str(i), detector_prompt="bed", image_path=str(path), bbox=[10, 10, 200, 150]))
    chat = Mock()
    monkeypatch.setattr(twins.cloud_ai, "chat_completion", chat)
    frame = (Image.new("RGB", (200, 200), "white"), [bed(LEFT), bed(RIGHT, .8)])

    def reply(batch, singles):
        """Tek soruları kutunun yerine göre yanıtla: istekler paralel gider."""
        def respond(messages, **kwargs):
            content = messages[0]["content"]
            if kwargs["max_tokens"] == 500:
                answer = batch
            else:
                picture = Image.open(BytesIO(base64.b64decode(content[5]["image_url"]["url"].split(",")[1])))
                answer = singles[0 if picture.getpixel((2, 250))[1] < 90 else 1]
            if isinstance(answer, BaseException):
                raise answer
            return answer if isinstance(answer, str) else json.dumps(answer)
        chat.side_effect = respond

    def run(frames=(frame,), **groups):
        return resolve_twins(frames, groups or {"bed": pair}, settings)

    return SimpleNamespace(settings=settings, pair=pair, chat=chat, reply=reply, run=run, frame=frame)


def test_boxes_are_resolved_when_both_questions_agree(cloud):
    cloud.reply({"1": "A", "2": "B"}, [{"choice": "B"}, {"choice": "A"}])
    assert cloud.run() == [{0: 4, 1: 7}]  # A = küçük kimlik
    calls = cloud.chat.call_args_list
    assert sorted(c.kwargs["max_tokens"] for c in calls) == [60, 60, 500]
    assert all(c.kwargs["model"] == "ana" and c.kwargs["temperature"] == 0 for c in calls)
    batch = next(c.args[0][0]["content"] for c in calls if c.kwargs["max_tokens"] == 500)
    single = next(c.args[0][0]["content"] for c in calls if c.kwargs["max_tokens"] == 60)
    assert batch[1] == single[3] and batch[3] == single[1]  # ters sıra
    assert "the headboard, the bed frame, the walls" in batch[-1]["text"] and '{"<box number>"' in batch[-1]["text"]
    assert '{"choice": "A" or "B" or "unsure"}' in single[-1]["text"]


@pytest.mark.parametrize("batch,singles,expected", [
    ({"1": "A", "2": "B"}, [{"choice": "A"}, {"choice": "A"}], {1: 7}),  # ilk kutuda çelişki
    ({"1": "A", "2": "unsure"}, [{"choice": "B"}, {"choice": "A"}], {0: 4}),
    ({"1": "A", "2": "A"}, [{"choice": "B"}, {"choice": "B"}], {}),  # iki ayrı kutu aynı yatak olamaz
    ("bozuk", [{"choice": "B"}, {"choice": "A"}], {}),
    ({"1": "A", "2": "B"}, [RuntimeError("gizli"), {"choice": "A"}], {1: 7}),
])
def test_unclear_boxes_stay_unassigned(cloud, caplog, batch, singles, expected):
    cloud.reply(batch, singles)
    assert cloud.run() == [expected]
    assert "gizli" not in caplog.text


@pytest.mark.parametrize("change", [
    lambda c: setattr(c.settings, "twin_anchors_enabled", False), lambda c: setattr(c.settings, "vlm_provider", "ollama"),
    lambda c: setattr(c.pair[0], "image_path", None), lambda c: setattr(c.pair[0], "bbox", None),
    lambda c: setattr(c.pair[1], "image_path", "/yok.jpg"), lambda c: c.pair.append(c.pair[0]), lambda c: c.pair.pop(),
])
def test_no_request_without_permission_two_anchors_and_photos(cloud, change):
    change(cloud)
    assert cloud.run() == [{}]
    cloud.chat.assert_not_called()


def test_job_timeout_escapes_and_expired_budget_leaves_boxes_unassigned(cloud, monkeypatch):
    cloud.reply(JobTimeoutException("süre"), [{"choice": "B"}, {"choice": "A"}])
    with pytest.raises(JobTimeoutException):
        cloud.run()
    monkeypatch.setattr(twins, "SECONDS", 0)
    cloud.chat.reset_mock()
    assert cloud.run() == [{}]
    cloud.chat.assert_not_called()
    assert vlm._budget.get() is None


def _match(monkeypatch, twin_ids, item_box):
    """Yatak eşleştirmesini gerçek `_match_frame` ile, tek eşyalı sahnede çalıştır."""
    anchors = {i: Anchor(id=i, name=str(i), detector_prompt="bed") for i in (4, 7)}
    frame = pipeline._Frame.prepare(Image.new("RGB", (200, 200)), 400)
    frame.dets, frame.twin_ids = [bed(LEFT), bed(RIGHT, .8), Detection("cup", item_box, .9)], twin_ids
    catalog = SimpleNamespace(
        anchors_by_prompt={"bed": list(anchors.values())}, anchor_by_id=anchors, shelf_ids=set(), no_chain=set(), refs={},
        no_ref=[SimpleNamespace(id=1, detector_prompt="cup")], no_ref_owners={"cup": 1}, item_prompts={1: {"cup"}},
        item_names={1: "bardak"}, stacks=[], stack_rooms=None, elsewhere=set(), seen_at=None, books=[],
    )
    pipeline._match_frame(Mock(), frame, catalog, SimpleNamespace(id=1, room_id=1), .35)
    pipeline._drop_near_undecided(frame)
    return frame, [(sg.relation, sg.anchor_id) for sg in frame.sightings]


def test_item_is_written_to_the_resolved_bed(monkeypatch):
    frame, rows = _match(monkeypatch, {0: 4, 1: 7}, Box(130, 20, 150, 50))
    assert set(frame.anchor_boxes) == {4, 7} and frame.anchor_boxes[7] == RIGHT and not frame.undecided
    assert rows == [(Relation.on, 7)]


def test_item_on_undecided_bed_is_not_written_next_to_the_other_bed(monkeypatch):
    frame, rows = _match(monkeypatch, {0: 4}, Box(130, 50, 150, 80))
    assert set(frame.anchor_boxes) == {4} and frame.undecided == [RIGHT]
    assert rows == [(None, None)]


def test_weak_relation_is_dropped_only_inside_undecided_furniture():
    frame = pipeline._Frame.prepare(Image.new("RGB", (400, 400)), 200)
    frame.undecided = [RIGHT]
    rows = [Sighting(relation=r, anchor_id=4, bbox=b) for r, b in (
        (Relation.next_to, [260, 100, 300, 160]), (Relation.on, [260, 100, 300, 160]), (Relation.next_to, [20, 100, 60, 160]),
        (Relation.next_to, None))]
    frame.sightings = rows
    pipeline._drop_near_undecided(frame)
    assert [sg.anchor_id for sg in rows] == [None, 4, 4, 4]

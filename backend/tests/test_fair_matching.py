"""Ortak eşanlamlı istem paylaşan eşyaların adil eşleştirilmesi (Görev 2.2: Y3, D7).
GPU yok: sahte Vision + bellekte SQLite. Sahte gömme, kırpmanın rengini okur: renk = eşyanın görünümü."""

import logging
import math
from unittest import mock

import pytest
from PIL import Image

from app.config import get_settings
from app.models import Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting
from app.spatial import Box
from app.worker import pipeline
from app.worker.matching import assign_greedy, compatible_item_costs, cosine_distance
from app.worker.vision import Detection

# --- Saf fonksiyonlar ---


@pytest.mark.parametrize("a, b", [([0.0, 0.0], [1.0, 0.0]), ([1.0, 0.0], [0.0, 0.0]), ([0.0, 0.0], [0.0, 0.0])])
def test_cosine_distance_zero_vector(a, b):
    assert cosine_distance(a, b) == 1.0


def test_cosine_distance_regular_vectors():
    assert cosine_distance([2.0, 0.0], [5.0, 0.0]) == pytest.approx(0.0)
    assert cosine_distance([1.0, 0.0], [0.0, 3.0]) == pytest.approx(1.0)
    assert cosine_distance([1.0, 0.0], [-1.0, 0.0]) == pytest.approx(2.0)


def test_compatible_item_costs_only_matching_prompts():
    embs = {0: [1.0, 0.0], 1: [1.0, 0.0], 2: [0.0, 1.0]}
    costs = compatible_item_costs(
        embs,
        {0: "bottle", 1: "phone", 2: "thermos"},
        {1: [[1.0, 0.0]], 2: [[1.0, 0.0]], 3: []},
        {1: {"thermos", "bottle"}, 2: {"water bottle", "bottle"}, 3: {"bottle"}},
    )
    # "phone" görünümü birebir aynı olsa da kimseye aday değil; referanssız eşya (3) matrise girmez.
    assert set(costs) == {(1, 0), (1, 2), (2, 0)}
    assert costs[(1, 0)] == pytest.approx(0.0) and costs[(1, 2)] == pytest.approx(1.0)


def test_compatible_item_costs_uses_nearest_reference():
    costs = compatible_item_costs({0: [1.0, 0.0]}, {0: "bottle"}, {1: [[0.0, 1.0], [1.0, 0.0]]}, {1: {"bottle"}})
    assert costs == {(1, 0): pytest.approx(0.0)}


def test_assign_greedy_tie_does_not_depend_on_input_order():
    pairs = [((2, 5), 0.1), ((1, 5), 0.1), ((1, 4), 0.1)]
    assert assign_greedy(dict(pairs), 0.35) == assign_greedy(dict(reversed(pairs)), 0.35) == {1: 4, 2: 5}


# --- _process ---

DESK = Box(0, 50, 100, 100)
SLOTS = [Box(10, 30, 20, 55), Box(40, 30, 50, 55), Box(70, 30, 80, 55)]  # hepsi masanın üstünde
THRESHOLD = 0.35


def vec(degrees: float) -> list[float]:
    """Verilen açıda birim vektör: iki vektörün kosinüs mesafesi = 1 - cos(açı farkı)."""
    rad = math.radians(degrees)
    return [math.cos(rad), math.sin(rad)] + [0.0] * (get_settings().embed_dim - 2)


def dist(degrees: float) -> float:
    return 1.0 - math.cos(math.radians(degrees))


@pytest.fixture
def run(db_session, tmp_path, monkeypatch):
    """run(items, detections) -> ({eşya adı: Sighting}, sahte Vision).
    items: (ad, istem, referans açısı | None); detections: (istem, görünüm açısı, güven), sırayla SLOTS'a yerleşir."""
    monkeypatch.setattr(get_settings(), "match_threshold", THRESHOLD)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", mock.Mock(return_value=[]))
    monkeypatch.setattr(pipeline, "ask_on", mock.Mock(side_effect=AssertionError("VLM'e sorulmamalı")))

    def _run(items, detections):
        image = Image.new("RGB", (200, 120))
        for (_, angle, _), box in zip(detections, SLOTS):
            image.paste((angle, 0, 0), (int(box.x1), int(box.y1), int(box.x2), int(box.y2)))
        path = tmp_path / "oda.png"
        image.save(path)

        room = Room(name="oda")
        db_session.add(room)
        db_session.flush()
        db_session.add(Anchor(room_id=room.id, name="çalışma masası", detector_prompt="desk"))
        names = {}
        for name, prompt, angle in items:
            item = Item(name=name, detector_prompt=prompt, aliases=[])
            db_session.add(item)
            db_session.flush()
            names[item.id] = name
            if angle is not None:
                db_session.add(ItemReference(item_id=item.id, image_path="ref.png", embedding=vec(angle)))
        obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path=str(path))
        db_session.add(obs)
        db_session.commit()

        def detect(img, prompts, *, imgsz=None):
            if imgsz is not None:
                assert imgsz == 640 and prompts == ["carpet", "desk", "rug"]
            found = [Detection("desk", DESK, 0.9)]
            found += [Detection(p, box, conf) for (p, _, conf), box in zip(detections, SLOTS)]
            return [d for d in found if d.prompt in prompts]

        v = mock.Mock()
        v.detect.side_effect = detect
        v.depth_map.return_value = None
        v.embed.side_effect = lambda crops: [vec(c.getpixel((c.width // 2, c.height // 2))[0]) for c in crops]
        monkeypatch.setattr(pipeline, "_vision", v)

        pipeline._process(db_session, obs)
        db_session.commit()
        rows = db_session.query(Sighting).filter(Sighting.observation_id == obs.id).all()
        assert len({r.item_id for r in rows}) == len(rows)
        return {names[r.item_id]: r for r in rows}, v

    return _run


def slot(sighting) -> int:
    return [b.x1 for b in SLOTS].index(sighting.bbox[0])


A = ("A", "thermos, bottle", 0)
B = ("B", "water bottle, bottle", 40)  # A'ya mesafesi 0.234: eşiğin altında, yani A da B'nin şişesini "tanır"


@pytest.mark.parametrize("items", [[A, B], [B, A]])
@pytest.mark.parametrize("angles", [(5, 38), (38, 5)])
def test_shared_synonym_each_item_gets_its_own_bottle(run, items, angles):
    rows, v = run(items, [("bottle", angles[0], 0.5), ("bottle", angles[1], 0.9)])
    assert slot(rows["A"]) == angles.index(5) and slot(rows["B"]) == angles.index(38)
    for name, off in (("A", 5), ("B", 2)):
        assert rows[name].detail["match_distance"] == pytest.approx(dist(off), abs=1e-4)
        assert rows[name].confidence == pytest.approx(1.0 - dist(off), abs=1e-4)
        assert rows[name].relation == Relation.on
    v.embed.assert_called_once()  # tüm adaylar tek seferde gömülür


@pytest.mark.parametrize("items", [[A, B], [B, A]])
def test_shared_synonym_single_bottle_goes_to_nearest_reference(run, items):
    """Y3'ün özü: tek şişe B'nin; A da eşiğin altında ama B daha yakın. Eskiden set sırası belirliyordu."""
    rows, _ = run(items, [("bottle", 38, 0.9)])
    assert set(rows) == {"B"}


def test_over_threshold_is_rejected(run):
    rows, _ = run([A], [("bottle", 60, 0.95)])  # mesafe 0.5 > 0.35
    assert rows == {}


def test_incompatible_prompt_is_not_matched_even_if_identical(run):
    rows, _ = run([A, ("telefon", "phone", 90)], [("phone", 0, 0.9)])  # görünüm A'nın aynısı ama istem "phone"
    assert rows == {}


@pytest.mark.parametrize("ref_first", [True, False])
def test_referenced_item_picks_first_then_unreferenced_gets_rest(run, ref_first):
    items = [("referanslı", "bottle", 0), ("referanssız", "bottle", None)]
    # Referanslının şişesi daha güvenli tespit: referanssız eşya önce seçseydi onu çalardı.
    rows, _ = run(items if ref_first else items[::-1], [("bottle", 3, 0.9), ("bottle", 80, 0.6)])
    assert slot(rows["referanslı"]) == 0 and slot(rows["referanssız"]) == 1
    assert rows["referanssız"].confidence == pytest.approx(0.6 * 0.7)
    assert "match_distance" not in rows["referanssız"].detail


def test_two_unreferenced_items_sharing_prompt_are_skipped(run, caplog):
    with caplog.at_level(logging.WARNING, logger="visroom.worker"):
        rows, v = run([("x", "bottle", None), ("y", "bottle", None)], [("bottle", 0, 0.9), ("bottle", 80, 0.8)])
    assert rows == {}
    assert caplog.text.count("atlandı") == 2
    v.embed.assert_not_called()


def test_unreferenced_item_still_matches_on_its_unique_prompt(run):
    rows, _ = run(
        [("x", "thermos, bottle", None), ("y", "bottle", None)], [("bottle", 0, 0.9), ("thermos", 80, 0.5)]
    )
    assert set(rows) == {"x"} and slot(rows["x"]) == 1  # daha güvenli ama ortak "bottle" alınmadı


def test_vlm_gets_the_matched_detection_prompt(run, monkeypatch):
    asked = mock.Mock()
    monkeypatch.setattr(pipeline, "_ask_vlm", asked)
    run([A], [("bottle", 2, 0.9)])
    assert [prompt for _, _, prompt in asked.call_args.args[1]] == ["bottle"]  # "thermos" (ilk istem) değil


def test_distractor_prompts_are_normalized(run, monkeypatch):
    monkeypatch.setattr(get_settings(), "distractor_prompts", [" Desk  Lamp, Monitor ", "BOTTLE"])
    _, v = run([A], [])
    # "BOTTLE" kullanıcının eşya istemiyle çakışır: çeldirici sayılmaz, ham haliyle de eklenmez.
    assert v.detect.call_args_list[0].args[1] == ["bottle", "desk", "desk lamp", "monitor", "thermos"]

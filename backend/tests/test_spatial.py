import numpy as np

from app.models import Relation
from app.spatial import (
    Box, best_anchor, contact_score, describe, group_stacks, inside_shelf, relation, shelf_level, stack_order,
)

DESK = Box(100, 300, 700, 600)
CHAIR = Box(720, 250, 950, 700)


def test_thermos_on_desk():
    thermos = Box(400, 180, 460, 320)
    rel, conf = relation(thermos, DESK)
    assert rel == Relation.on and conf > 0.9


def test_bag_under_desk():
    bag = Box(300, 480, 420, 590)
    assert relation(bag, DESK)[0] == Relation.under


def test_next_to_chair_and_priority_prefers_on():
    thermos = Box(640, 220, 700, 320)  # masanın sağ ucunda, sandalyeye bitişik
    assert relation(thermos, CHAIR)[0] == Relation.next_to
    anchor_id, rel, _ = best_anchor(thermos, {1: DESK, 2: CHAIR})
    assert (anchor_id, rel) == (1, Relation.on)


def test_depth_rejects_far_object():
    near_desk = Box(100, 300, 700, 600, depth=10.0)
    far_thermos = Box(400, 180, 460, 320, depth=2.0)
    assert relation(far_thermos, near_desk) is None


def test_shelf_level_counts_from_bottom():
    shelf = Box(0, 0, 200, 400)
    assert shelf_level(Box(10, 330, 60, 395), shelf, 4) == 1
    assert shelf_level(Box(10, 10, 60, 95), shelf, 4) == 4


def test_stack_grouping_top_to_bottom():
    books = [Box(10, 60, 110, 80), Box(12, 40, 108, 60), Box(8, 80, 112, 100), Box(300, 80, 400, 100)]
    groups = group_stacks(books)
    assert [1, 0, 2] in groups and [3] in groups


def test_stack_order_top_first():
    books = [Box(10, 60, 110, 80), Box(12, 40, 108, 60), Box(8, 80, 112, 100)]
    assert stack_order(books) == [1, 0, 2]
    assert stack_order([]) == []


# --- inside_shelf: raf içi ---

SHELF = Box(100, 0, 300, 400, depth=100.0)


def test_inside_shelf_book_within_shelf():
    assert inside_shelf(Box(150, 100, 200, 180, depth=110.0), SHELF)
    assert inside_shelf(Box(150, 100, 200, 180), SHELF)  # derinlik yoksa yalnız geometri


def test_inside_shelf_rejects_outside():
    assert not inside_shelf(Box(400, 100, 450, 180, depth=100.0), SHELF)  # yanda
    assert not inside_shelf(Box(260, 100, 360, 180, depth=100.0), SHELF)  # yatayda çoğu dışarıda
    assert not inside_shelf(Box(150, 420, 200, 480, depth=100.0), SHELF)  # altında (merkez kutunun dışında)


def test_inside_shelf_rejects_depth_mismatch():
    # 2B'de rafın içinde ama kameraya çok yakın: rafın önünde tutulan/duran bir şey.
    assert not inside_shelf(Box(150, 100, 200, 180, depth=200.0), SHELF)


# --- contact_score: destek bölgesine yerel temas ---

H, W = 200, 200
RAMP = np.repeat(np.linspace(50, 250, H, dtype=np.float32)[:, None], W, axis=1)  # pürüzsüz yüzey: aşağı = yakın


def _rect(x1, y1, x2, y2):
    m = np.zeros((H, W), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def _box(m):
    ys, xs = np.nonzero(m)
    return Box(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1), mask=m)


REGION = _rect(0, 100, 200, 200)  # destek bölgesi (masa + üstündekiler)


def test_contact_touching_same_surface():
    obj = _box(_rect(50, 60, 100, 100))  # tabanı bölgenin hemen üstünde
    assert contact_score(obj, REGION, RAMP) == 1.0
    assert contact_score(obj, REGION, None) == 1.0


def test_contact_small_gap_is_tolerated():
    obj = _box(_rect(50, 60, 100, 95))  # 5 px boşluk: tespit edilmeyen kâğıt vb.
    assert contact_score(obj, REGION, RAMP) > 0


def test_contact_rejects_depth_jump():
    depth = RAMP.copy()
    depth[100:] += 60.0  # bölge başka bir yüzey: örtülme sınırında keskin sıçrama
    obj = _box(_rect(50, 60, 100, 100))
    assert contact_score(obj, REGION, depth) == 0.0


def test_contact_rejects_large_gap():
    obj = _box(_rect(50, 20, 100, 60))  # 40 px boşluk > erişim (CONTACT_REACH, 0.3·h)
    assert contact_score(obj, REGION, RAMP) == 0.0
    assert contact_score(obj, REGION, None) == 0.0


def test_contact_empty_region():
    obj = _box(_rect(50, 60, 100, 100))
    assert contact_score(obj, np.zeros((H, W), dtype=bool), RAMP) == 0.0


def test_describe_stack_bottom():
    text = describe(Relation.inside, "kitaplık", {"shelf_level": 1, "stack_position": 4, "stack_size": 4})
    assert text == "kitaplık, alttan 1. raf, 4 kitaptan oluşan yığının en altında"


def test_describe_stack_middle_has_no_double_dot():
    text = describe(Relation.inside, "kitaplık", {"shelf_level": 1, "stack_position": 2, "stack_size": 4})
    assert text.endswith("yığında üstten 2. sırada")

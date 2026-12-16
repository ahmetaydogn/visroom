from app.models import Relation
from app.spatial import Box, best_anchor, describe, group_stacks, relation, shelf_level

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


def test_describe_stack_bottom():
    text = describe(Relation.inside, "kitaplık", {"shelf_level": 1, "stack_position": 4, "stack_size": 4})
    assert text == "kitaplık, alttan 1. raf, 4 kitaptan oluşan yığının en altında"


def test_describe_stack_middle_has_no_double_dot():
    text = describe(Relation.inside, "kitaplık", {"shelf_level": 1, "stack_position": 2, "stack_size": 4})
    assert text.endswith("yığında üstten 2. sırada")

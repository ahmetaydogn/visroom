"""Destek yüzeyi kuralı: yukarıdan çekilmiş bir masa sahnesini sentetik maskelerle kuruyoruz.

Sahne (900x1600, oda3.webp'ye benzer):
- Masa yüzeyi: y 365-896 arası, x 16-691 (yukarıdan bakınca kutunun çoğunu kaplar).
- Derinlik: masa yüzeyi bir düzlem, d = 50 + 200·y/900 (aşağıdaki satırlar kameraya yakın).
"""

import numpy as np

from app.models import Relation
from app.spatial import Box, base_points, best_anchor, convex_hull, inside_hull, relation, support_score

H, W = 900, 1600
DEPTH = np.repeat(np.linspace(50, 250, H, dtype=np.float32)[:, None], W, axis=1)  # aşağı = yakın


def mask_rect(x1, y1, x2, y2):
    m = np.zeros((H, W), dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def box_from(m, **kw):
    ys, xs = np.nonzero(m)
    return Box(float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1), mask=m, **kw)


DESK = box_from(mask_rect(16, 365, 691, 896))


def test_base_points_are_inside_bottom_edge():
    m = mask_rect(10, 10, 20, 30)  # en alt satır 29
    rows, cols = base_points(m, margin=0.0, inset=2)
    assert set(rows.tolist()) == {27}
    assert set(cols.tolist()) == set(range(10, 20))


def test_convex_hull_and_inside():
    pts = np.array([[0, 0], [10, 0], [10, 10], [0, 10], [5, 5]])
    hull = convex_hull(pts)
    assert len(hull) == 4
    inside = inside_hull(hull, np.array([5.0, 15.0]), np.array([5.0, 5.0]))
    assert inside.tolist() == [True, False]


def test_headphones_in_middle_of_desk_seen_from_above():
    # Eski kutu kuralı bunu kaçırıyordu: taban (758) masanın "üst bandının" (y1 + 0.6h = 684) altında.
    headphones = box_from(mask_rect(388, 637, 528, 758))
    rel, score = relation(headphones, DESK, DEPTH)
    assert rel == Relation.on and score > 0.9


def test_laptop_at_back_of_desk_is_on_desk():
    # Eski kod masanın ORTANCA derinliğine bakıp laptopu "uzak" sayıyordu. Yerel derinlik aynı.
    laptop = box_from(mask_rect(73, 294, 474, 574))
    assert relation(laptop, DESK, DEPTH)[0] == Relation.on


def test_picture_on_wall_above_desk_is_not_on():
    # Resmin altı duvar: temas şeridi masa maskesine düşmüyor.
    picture = box_from(mask_rect(300, 100, 400, 250))
    assert relation(picture, DESK, DEPTH) is None or relation(picture, DESK, DEPTH)[0] != Relation.on


def test_object_close_to_camera_overlapping_desk_in_2d_is_not_on():
    # 2B'de masanın üstüne düşüyor ama derinliği çok yakın (ör. kameraya tutulmuş bir kupa).
    near = DEPTH.copy()
    cup_mask = mask_rect(300, 500, 360, 600)
    near[cup_mask] = 255.0
    cup = box_from(cup_mask)
    assert support_score(cup, DESK, near) == 0.0
    # Derinlik vermeseydik masada sayardık; kuralı derinlik kurtarıyor.
    assert support_score(cup, DESK, None) > 0.9


def test_bag_on_floor_in_front_of_desk_is_not_on():
    # Masa 700. satırda bitiyor; çanta önünde, zeminde (taban noktaları masanın zarfının dışında).
    desk = box_from(mask_rect(16, 365, 691, 700))
    bag = box_from(mask_rect(300, 760, 420, 880))
    r = relation(bag, desk, DEPTH)
    assert r is None or r[0] != Relation.on


def test_on_desk_beats_next_to_chair():
    chair = box_from(mask_rect(606, 351, 748, 865))
    wallet = box_from(mask_rect(563, 564, 642, 618))  # sandalyeye bitişik, masanın sağ ucunda
    anchor_id, rel, _ = best_anchor(wallet, {1: DESK, 2: chair}, DEPTH)
    assert (anchor_id, rel) == (1, Relation.on)


def test_book_in_bookshelf_is_not_on_bookshelf():
    shelf = box_from(mask_rect(300, 0, 640, 360))
    book = box_from(mask_rect(400, 100, 420, 180))
    r = relation(book, shelf, DEPTH, shelf=True)
    assert r is None or r[0] != Relation.on


def test_depth_range_keeps_far_end_of_big_anchor():
    # Maskesiz yol: büyük çapanın derinlik ARALIĞI (10, 90). Uzak uçtaki nesne de uyumlu.
    desk = Box(100, 300, 700, 600, depth=150.0, depth_range=(80.0, 220.0))
    bag = Box(300, 480, 420, 590, depth=90.0)
    assert relation(bag, desk)[0] == Relation.under


def test_cluttered_desk_with_holes_in_mask():
    # Gerçek fotoğraftaki durum: maske, eşyaların ve dağınıklığın olduğu yerlerde delikli.
    desk_mask = mask_rect(16, 365, 691, 896)
    desk_mask[280 + 200:620, 60:500] = False  # laptopun altındaki kâğıt/ilaç kutuları bölgesi maskede yok
    desk = box_from(desk_mask)
    laptop = box_from(mask_rect(73, 294, 474, 574))
    assert relation(laptop, desk, DEPTH)[0] == Relation.on


def test_bag_on_floor_under_desk_inside_hull_is_not_on():
    # 2B'de masanın zarfına düşüyor ama zemin, masa düzleminden uzak (daha küçük disparity).
    depth = DEPTH.copy()
    bag_mask = mask_rect(300, 700, 420, 800)
    depth[bag_mask] -= 60.0  # zemin: masa düzleminin tahmininden belirgin uzak
    bag = box_from(bag_mask)
    assert support_score(bag, DESK, depth) == 0.0


def test_floor_blob_in_mask_is_not_surface():
    # oda1'deki durum: maske = tabla + iki ayak + maskeye karışmış halı parçası.
    # Halı, tabla düzleminin uzantısından belirgin uzak (daha küçük disparity).
    from app.spatial import surface_mask

    m = mask_rect(100, 300, 700, 450) | mask_rect(120, 450, 160, 700) | mask_rect(640, 450, 680, 700)
    rug = mask_rect(100, 700, 600, 850)
    m |= rug
    depth = DEPTH.copy()
    depth[rug] -= 60.0
    surface, _ = surface_mask(box_from(m), depth)
    assert surface[300:450, 100:700].mean() > 0.9   # tabla duruyor
    assert not surface[rug].any()          # halı gitti


def test_chair_in_front_of_desk_with_floor_in_mask_is_not_on():
    m = mask_rect(100, 300, 700, 450) | mask_rect(120, 450, 160, 700) | mask_rect(640, 450, 680, 700)
    rug = mask_rect(100, 700, 600, 850)
    m |= rug
    depth = DEPTH.copy()
    depth[rug] -= 60.0
    desk = box_from(m)
    seat = box_from(mask_rect(300, 560, 520, 690))  # sandalye: tabanı halının hemen üstünde
    depth[seat.mask] = depth[701, 300]               # halıyla aynı derinlikte (yerde)
    r = relation(seat, desk, depth)
    assert r is None or r[0] != Relation.on


def test_merge_overlapping_desk_halves_but_not_separate_table():
    from app.spatial import merge_parts

    left = box_from(mask_rect(0, 200, 960, 1000))
    right = box_from(mask_rect(610, 200, 1600, 1000))
    side_table = box_from(mask_rect(1300, 50, 1500, 150))  # ayrı duran sehpa: örtüşmüyor
    merged = merge_parts(left, [right, side_table])
    assert (merged.x1, merged.x2) == (0, 1600)
    assert merged.mask[500, 1200] and not merged.mask[100, 1400]


def test_vlm_candidate_only_when_overlapping_anchor():
    from app.spatial import vlm_candidate

    desk = Box(100, 300, 700, 600)
    assert vlm_candidate(Box(300, 400, 400, 500), desk)        # masanın içinde
    assert not vlm_candidate(Box(900, 100, 1000, 200), desk)   # uzakta: sormaya değmez


def test_vlm_answer_parsing():
    from app.worker.vlm import parse_answer

    assert parse_answer("Yes.") is True
    assert parse_answer(" no") is False
    assert parse_answer("Evet") is True
    assert parse_answer("I think it might be") is None

"""Y8: duvar taşması, yan panel ve parçalı masa. Yalnızca sentetik maskeler ve ters derinlik."""

from dataclasses import replace

import numpy as np
import pytest

from app.models import Relation
from app.spatial import (
    Box, is_horizontal_plane, merge_parts_indices, relation, select_anchor_parts, support_chain, surface_mask,
)

H, W = 200, 200
Y, X = np.mgrid[:H, :W]


def rect(left, top, right, bottom):
    mask = np.zeros((H, W), dtype=bool)
    mask[top:bottom, left:right] = True
    return Box(left, top, right, bottom, mask=mask)


@pytest.mark.parametrize("split, jump", [(80, 0.0), (100, 0.5), (120, 1.5)])
def test_wall_above_table_is_not_support(split, jump):
    # Orta bant iki düzlemi de kesiyor. Aradaki basamak tek başına tabla eğimi sayılmamalı.
    depth = np.where(Y < split, 1 - 0.002 * (Y - split), 1 + jump + 0.005 * (Y - split))
    desk = rect(0, 0, W, H)
    cup = rect(60, 130, 90, 175)
    picture = rect(30, 10, 75, 50)
    surface, plane = surface_mask(desk, depth)
    assert plane[1] == pytest.approx(0.005)
    assert not surface[:split].any()
    assert surface[split + 10:].all()
    desk = replace(desk, support=support_chain(desk, [picture, cup], depth))
    assert not desk.support[picture.mask].any()
    assert relation(cup, desk, depth)[0] == Relation.on
    result = relation(picture, desk, depth)
    assert result is None or result[0] != Relation.on


def test_narrow_top_beats_larger_horizontal_carpet():
    # oda1: üst tabla %21, alt halı %79. İki düzlem de yataylık şartını sağlıyor.
    top = rect(0, 0, 80, 80).mask
    carpet = rect(0, 80, W, H).mask
    depth = np.where(Y < 80, 1 + 0.005 * Y, 0.1 + 0.003 * Y)
    desk = Box(0, 0, W, H, mask=top | carpet)
    surface, plane = surface_mask(desk, depth)
    np.testing.assert_array_equal(surface, top)
    assert plane[1] == pytest.approx(0.005)
    assert relation(rect(20, 100, 60, 160), desk, depth)[0] != Relation.on


@pytest.mark.parametrize("width", [1, 25])
def test_sparse_or_low_fraction_top_falls_through_to_middle(width):
    # 40 piksel (daginik13) veya geçerli eğime rağmen yalnızca %6,5 (daginik46).
    upper = rect(0, 0, width, 40).mask
    table = rect(0, 80, 120, H).mask
    main = Box(0, 0, 120, H, mask=upper | table)
    depth = np.where(Y < 40, 0.1 + 0.003 * Y, 1 + 0.01 * Y)
    surface, plane = surface_mask(main, depth)
    np.testing.assert_array_equal(surface, table)
    assert plane[1] == pytest.approx(0.01)
    merged, taken = merge_parts_indices(main, [rect(100, 80, W, H)], depth)
    assert taken == [0]
    assert surface_mask(merged, depth)[0][80:].all()


@pytest.mark.parametrize("slope", [-0.2, 0.2])
def test_noisy_surface_keeps_mask_without_plane(slope):
    depth = np.random.default_rng(42).uniform(size=(H, W)) + slope * Y / H
    desk = rect(0, 0, W, H)
    surface, plane = surface_mask(desk, depth)
    assert plane is None and surface is desk.mask
    np.testing.assert_array_equal(support_chain(desk, [], depth), desk.mask)


def test_small_top_without_wall_keeps_mask_but_not_plane():
    # masa01: yatay tabla %19, alt gövde dikey. Üst bantta duvar kanıtı yok.
    top = rect(0, 0, 80, 70).mask
    body = rect(0, 80, W, H).mask
    desk = Box(0, 0, W, H, mask=top | body)
    depth = np.where(Y < 70, 1 + 0.005 * Y, 0.55 - 0.001 * Y)
    surface, plane = surface_mask(desk, depth)
    assert plane is None and surface is desk.mask
    other = rect(0, 80, W, H)
    main, merged, taken = select_anchor_parts([desk, other], {0: 0.8, 1: 0.5}, depth)
    assert main == 0 and merged is desk and not taken


@pytest.mark.parametrize("ax, by, horizontal", [
    (0.80, 0.20, True), (-0.80, 0.20, True), (0.0, 0.02, True),
    (0.52, 0.31, True), (-0.43, 0.70, True),   # masa2, yandan
    (0.0, 0.26, True), (0.0, -0.03, False), (0.0, 0.0, False),
])
def test_normalized_orientation(ax, by, horizontal):
    h, w, span = 600, 1200, 5.0
    plane = np.array([ax * span / w, by * span / h, 2.0])
    assert is_horizontal_plane(plane, (h, w), span) is horizontal


def test_oblique_table_is_accepted():
    depth = 1 + 0.80 * X / W + 0.20 * Y / H
    surface, plane = surface_mask(rect(0, 0, W, H), depth)
    assert surface.all()
    np.testing.assert_allclose(plane[:2], [0.80 / W, 0.20 / H])


def test_table_after_large_wall():
    # masa40: %83 duvar, kalan %17'nin %92'si tabla.
    table = (Y >= 166) & (X < 184)
    depth = np.where(Y < 166, 1 - 0.36 * Y / H, 0.2)
    depth[table] = (1.2 + 1.41 * Y / H + 0.13 * X / W)[table]
    surface, plane = surface_mask(rect(0, 0, W, H), depth)
    assert plane[1] == pytest.approx(1.41 / H)
    np.testing.assert_array_equal(surface, table)


def test_tiny_table_tip_does_not_rescue_wall():
    # daginik19: duvardan geriye yalnızca %6 kalıyor.
    depth = np.where(Y < 188, 1 - 0.41 * Y / H, 1 + 0.6 * Y / H)
    wall, desk = rect(0, 0, W, H), rect(0, 188, W, H)
    surface, plane = surface_mask(wall, depth)
    assert plane is None and not surface.any()
    main, merged, taken = select_anchor_parts([wall, desk], {0: 0.7, 1: 0.52}, depth)
    assert main == 1 and merged is desk and not taken


def test_small_top_must_cover_half_the_nonwall_pixels():
    # %15 toplam pay yeterli görünse de kalan %35'in yarısından az.
    depth = np.where(Y < 130, 1 - 0.4 * Y / H, np.where(Y < 160, 1 + Y / H, 0.4 - 0.1 * Y / H))
    surface, plane = surface_mask(rect(0, 0, W, H), depth)
    assert plane is None and not surface.any()


def test_flat_wall_in_variable_scene_is_not_a_table():
    wall = rect(10, 0, 150, H)
    depth = np.where(wall.mask, 1.0, Y / H)
    surface, plane = surface_mask(wall, depth)
    assert plane is None and not surface.any()


def test_maskless_first_candidate_does_not_hide_valid_table():
    boxes = [Box(0, 0, W, H), rect(0, 0, 120, H), rect(100, 0, W, H)]
    main, merged, taken = select_anchor_parts(boxes, {0: 0.9, 1: 0.7, 2: 0.6}, 1 + Y / H)
    assert main == 1 and taken == [2] and merged.mask.all()


def test_high_confidence_wall_replaced_and_only_table_parts_taken():
    # daginik19: kutu örtüşüyor, fakat en güvenli adayın maskesi dikey duvar.
    depth = np.where(Y < 80, 1 - 0.002 * Y, 1 + 0.005 * Y)
    wall = Box(0, 0, W, H, mask=rect(0, 0, W, 80).mask)
    left, middle, right = rect(0, 80, 80, H), rect(70, 80, 150, H), rect(140, 80, W, H)
    # Arada eşya var. Sağ parça ancak orta parça birleştikten sonra sol parçaya bağlanır.
    boxes = [wall, rect(10, 10, 20, 20), right, left, middle]
    main, merged, taken = select_anchor_parts(boxes, {0: 0.70, 2: 0.38, 3: 0.52, 4: 0.31}, depth)
    assert main == 3
    assert taken == [2, 4]
    np.testing.assert_array_equal(merged.mask, Y >= 80)
    np.testing.assert_array_equal(surface_mask(merged, depth)[0], merged.mask)
    assert not left.mask[:, 80:].any()  # girdiye dokunulmadı


def test_vertical_extension_rejected_even_with_small_median_error():
    # Duvarın yeni pikselleri tablanın uzantısına %8'den yakın, fakat ters eğimli.
    desk = rect(0, 0, 120, H)
    strip = rect(90, 92, W, 108)
    depth = np.where(X < 120, 1 + 0.005 * Y, 1.5 - 0.003 * (Y - 100))
    merged, taken = merge_parts_indices(desk, [strip], depth)
    assert merged is desk and taken == []


def test_displaced_horizontal_extension_still_rejected():
    # oda2: yeni parça yatay olsa da ana düzleme göre %13 kadar uzakta.
    desk = rect(0, 0, 120, H)
    other = rect(90, 0, W, H)
    depth = 1 + Y / H + 0.13 * (X >= 120)
    assert merge_parts_indices(desk, [other], depth)[1] == []


def test_only_vertical_candidates_do_not_create_a_table():
    boxes = [rect(0, 0, 130, H), rect(70, 0, W, H)]
    depth = 2 - Y / H
    main, merged, taken = select_anchor_parts(boxes, {0: 0.4, 1: 0.8}, depth)
    assert main == 1 and merged is boxes[1] and not taken
    assert surface_mask(merged, depth)[1] is None
    assert relation(rect(80, 10, 110, 60), merged, depth)[0] != Relation.on
    # Aynı dikey geometri kitaplık için geçerli.
    assert select_anchor_parts(boxes, {0: 0.4, 1: 0.8}, depth, shelf=True)[2] == [0]


def test_shelf_chain_uses_updated_median_instead_of_top_plane():
    left, middle, right = rect(0, 0, 50, 160), rect(40, 0, 135, 160), rect(125, 0, W, 160)
    depth = np.ones((H, W))
    depth[right.mask] = 0.75
    depth[middle.mask] = 0.50
    depth[left.mask] = 0.25
    depth[:60, :50] = 0.0
    # Aralık 1. Üst dilimdeki düzlem 0, orta parçanın yeni piksellerinde hata 0,50.
    # Sağ parça ilk turda sola değmez. İkinci turda ortanca 0,25'ten 0,50'ye çıkmıştır.
    main, merged, taken = select_anchor_parts(
        [left, right, middle], {0: 0.9, 1: 0.8, 2: 0.7}, depth, shelf=True,
    )
    assert main == 0 and taken == [1, 2]
    np.testing.assert_array_equal(merged.mask, left.mask | middle.mask | right.mask)


def test_shelf_rejects_overlapping_object_at_different_depth():
    shelf, other = rect(0, 0, 120, 160), rect(100, 0, W, 160)
    depth = np.ones((H, W))
    depth[other.mask] = 0.51
    depth[shelf.mask] = 0.25
    depth[160:180] = 0
    main, merged, taken = select_anchor_parts([shelf, other], {0: 0.9, 1: 0.8}, depth, shelf=True)
    assert main == 0 and merged is shelf and taken == []


@pytest.mark.parametrize("missing", ["depth", "main_mask", "part_mask", "empty_main", "empty_part"])
def test_shelf_uses_overlap_when_depth_cannot_be_compared(missing):
    shelf, part = rect(0, 0, 120, H), rect(100, 0, W, H)
    depth = None if missing == "depth" else X / W
    if missing in ("main_mask", "empty_main"):
        shelf = replace(shelf, mask=None if missing == "main_mask" else np.zeros_like(shelf.mask))
    if missing in ("part_mask", "empty_part"):
        part = replace(part, mask=None if missing == "part_mask" else np.zeros_like(part.mask))
    assert select_anchor_parts([shelf, part], {0: 0.9, 1: 0.8}, depth, shelf=True)[2] == [1]


@pytest.mark.parametrize("depth", [None, np.ones((H, W))], ids=["missing", "constant"])
def test_uninformative_depth_preserves_mask_and_confidence_order(depth):
    boxes = [rect(0, 0, 130, H), rect(70, 0, W, H)]
    main, merged, taken = select_anchor_parts(boxes, {0: 0.3, 1: 0.8}, depth)
    assert main == 1 and taken == [0]
    surface, plane = surface_mask(merged, depth)
    assert surface.all()
    assert (plane is None) == (depth is None)
    assert relation(rect(20, 10, 50, 40), merged, depth)[0] == Relation.on

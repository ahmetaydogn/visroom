"""Görev 1.3 geometri düzeltmeleri (O1, O2). Sentetik maske ve derinlikle, GPU'suz."""

import numpy as np

from app import spatial
from app.models import Relation
from app.spatial import (
    Box, merge_parts, merge_parts_indices, neighbors, relation, support_chain, support_score,
)

H, W = 200, 200


def _table_with_carpet():
    """Masa tablası (satır 10-90) eğimli bir düzlem; YOLOE'nin maskeye kattığı halı (satır 90-199) uzak ve düz.
    Halı pikselleri tabladan ~3,5 kat fazla: bütün maskeye düzlem uydurulursa halıya oturur."""
    yy, _ = np.mgrid[0:H, 0:W]
    depth = np.full((H, W), 0.2)
    depth[10:90, :] = 1.0 + 0.01 * yy[10:90, :]
    main_mask = np.zeros((H, W), dtype=bool)
    main_mask[10:90, 20:100] = True   # masanın sol yarısı
    main_mask[90:200, :] = True       # halı
    main = Box(0, 10, 200, 200, mask=main_mask)
    return depth, main


def _part(rows, cols):
    m = np.zeros((H, W), dtype=bool)
    m[rows, cols] = True
    return Box(cols.start, rows.start, cols.stop, rows.stop, mask=m)


def test_merge_parts_plane_ignores_carpet_pixels():
    """O1: düzlem maskenin üst dilimine uydurulur; masanın sağ yarısı (aynı düzlem) birleşir.
    Eski kod (fit_plane(depth, main.mask)) düzlemi halıya oturtup sağ yarıyı reddediyordu."""
    depth, main = _table_with_carpet()
    right_half = _part(slice(10, 90), slice(90, 180))
    old_plane = spatial.fit_plane(depth, main.mask)
    assert not spatial._coplanar(right_half, main, old_plane, depth)  # eski davranışın hatası

    merged, taken = merge_parts_indices(main, [right_half], depth)
    assert taken == [0]
    assert merged.x2 == 200 and merged.mask[50, 170]


def test_merge_parts_indices_reports_only_really_merged():
    """O1: örtüşen ama düzlemde olmayan parça (sehpa) indekslerde yer almaz; pipeline onu 'used' saymaz."""
    depth, main = _table_with_carpet()
    right_half = _part(slice(10, 90), slice(90, 140))
    coffee_table = _part(slice(50, 130), slice(150, 200))
    depth[50:90, 150:200] = 3.0  # yakın ve düz: masa düzlemine uymaz
    merged, taken = merge_parts_indices(main, [coffee_table, right_half], depth)
    assert taken == [1]
    assert merged.mask[50, 120] and not merged.mask[70, 170]


def test_merge_parts_nothing_merged_returns_main_and_empty():
    depth, main = _table_with_carpet()
    far = _part(slice(0, 5), slice(0, 5))  # main'in kutusuyla örtüşmüyor
    merged, taken = merge_parts_indices(main, [far], depth)
    assert merged is main and taken == []
    assert merge_parts(main, [far], depth) is main  # geriye uyumlu sarmalayıcı


def test_merge_parts_without_depth_merges_overlapping():
    a = Box(0, 0, 100, 50)
    b = Box(90, 0, 200, 50)
    c = Box(300, 0, 400, 50)
    merged, taken = merge_parts_indices(a, [c, b])
    assert taken == [1] and (merged.x1, merged.x2) == (0, 200)


def _desk_with_items():
    depth = np.ones((H, W))
    desk_mask = np.zeros((H, W), dtype=bool)
    desk_mask[100:160, 20:180] = True
    desk = Box(20, 100, 180, 160, mask=desk_mask)
    on = np.zeros((H, W), dtype=bool)
    on[80:130, 50:70] = True
    off = np.zeros((H, W), dtype=bool)
    off[0:20, 0:20] = True
    return depth, desk, Box(50, 80, 70, 130, mask=on), Box(0, 0, 20, 20, mask=off)


def test_support_chain_computes_surface_once(monkeypatch):
    """O1 performans: yüzey/zarf her eşya ve tur için değil, bir kez hesaplanır; sonuç değişmez."""
    depth, desk, on_item, off_item = _desk_with_items()
    calls = []
    real = spatial.surface_mask
    monkeypatch.setattr(spatial, "surface_mask", lambda *a, **k: calls.append(1) or real(*a, **k))
    region = support_chain(desk, [on_item, off_item] * 5, depth)
    assert len(calls) == 1
    assert region[90, 60] and not region[5, 5]


def test_support_score_unchanged_by_refactor():
    depth, desk, on_item, off_item = _desk_with_items()
    assert support_score(on_item, desk, depth) > 0
    assert support_score(off_item, desk, depth) == 0.0
    assert support_score(on_item, Box(0, 0, 10, 10), depth) == 0.0  # maskesiz çapa


def test_neighbors_treats_shelf_anchor_as_shelf():
    """O2: kitaplığın maskesine basan eşya, shelf=False iken 'üstünde' sayılıp komşu listesinden düşüyordu."""
    shelf_mask = np.zeros((H, W), dtype=bool)
    shelf_mask[20:180, 100:180] = True
    bookshelf = Box(100, 20, 180, 180, mask=shelf_mask)
    obj = Box(90, 40, 120, 80)  # kitaplığın üst yarısıyla örtüşüyor

    assert relation(obj, bookshelf)[0] == Relation.on            # normal çapa gibi: "üstünde"
    assert relation(obj, bookshelf, shelf=True)[0] == Relation.next_to
    assert neighbors(obj, {7: bookshelf}) == []
    assert neighbors(obj, {7: bookshelf}, shelves={7}) == [7]
    assert neighbors(obj, {7: bookshelf}, exclude=7, shelves={7}) == []


def test_neighbors_passes_shelf_flag(monkeypatch):
    seen = {}

    def fake_relation(obj, box, depth=None, shelf=False):
        seen[box.x1] = shelf
        return None

    monkeypatch.setattr(spatial, "relation", fake_relation)
    neighbors(Box(0, 0, 1, 1), {1: Box(10, 0, 20, 10), 2: Box(30, 0, 40, 10)}, shelves={2})
    assert seen == {10: False, 30: True}

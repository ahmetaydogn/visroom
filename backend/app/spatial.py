"""Konum ilişkisi kuralları. GPU veya veritabanı gerektirmez, test edilebilir (sadece numpy).

Koordinatlar piksel cinsinden, görüntü ekseni: y aşağı doğru artar.
Derinlik (depth) verilirse Depth Anything'in göreli derinliği kullanılır: büyük değer = yakın.

İki yol var:
- Maske varsa (YOLOE-seg): "üstünde" için temas noktası kuralı (support_score). Kamera açısından bağımsız.
- Maske yoksa: kutu geometrisi kuralları (eski yol; önden çekilmiş fotoğraflarda iyi çalışır).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from .models import Relation
from .textmatch import normalize


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    depth: float | None = None  # kutudaki/maskedeki ortanca göreli derinlik
    # (alt, üst) yüzdelik: büyük çapaların (masa, yatak) tek bir derinliği yoktur, bir aralığı vardır.
    depth_range: tuple[float, float] | None = None
    # Görüntü boyutunda bool maske (YOLOE-seg). Karşılaştırmaya ve repr'a girmez.
    mask: np.ndarray | None = field(default=None, compare=False, repr=False)
    # Çapanın destek bölgesi: maskesi + üstünde duran şeyler (klavye, kitap...). support_chain doldurur.
    support: np.ndarray | None = field(default=None, compare=False, repr=False)

    @property
    def w(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def h(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2


def x_overlap(a: Box, b: Box) -> float:
    return max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))


def y_overlap(a: Box, b: Box) -> float:
    return max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))


# Aynı nesne iki istemle ("thermos" + "water bottle") iki kutu alabilir. Bu kadar örtüşen kutular tek nesnedir.
SAME_OBJECT_IOU = 0.5


def box_iou(a: Box, b: Box) -> float:
    """İki kutunun kesişim alanının birleşim alanına oranı."""
    inter = x_overlap(a, b) * y_overlap(a, b)
    return inter / max(a.w * a.h + b.w * b.h - inter, 1e-6)


def depth_compatible(a: Box, b: Box, tol: float = 0.25) -> bool:
    """a (nesne), b (çapa) ile derinlikte uyumlu mu? Derinlik yoksa evet say.
    Çapanın derinlik aralığı varsa nesne o aralığa (payıyla) düşmeli; yoksa ortancalar karşılaştırılır."""
    if a.depth is None or b.depth is None:
        return True
    if b.depth_range is not None:
        lo, hi = b.depth_range
        margin = tol * max(abs(lo), abs(hi), 1e-6)
        return lo - margin <= a.depth <= hi + margin
    scale = max(abs(a.depth), abs(b.depth), 1e-6)
    return abs(a.depth - b.depth) / scale <= tol


# --- destek yüzeyi kuralı (maskeli) ---
#
# Fikir: masa yüzeyi bir düzlemdir. Depth Anything'in göreli ters derinliği (disparity) bir düzlem üzerinde
# görüntü koordinatlarının doğrusal fonksiyonudur: d ≈ a·x + b·y + c. Bir eşya masanın üstündeyse
#   1) taban noktaları masa maskesinin dış bükey zarfının içindedir (eşyaların açtığı delikler ve dağınıklık dahil),
#   2) tabanının derinliği, masa düzleminin o noktadaki tahminine uyar (zemindeki çanta, duvardaki resim uymaz).

SUPPORT_MIN = 0.6        # taban noktalarının en az bu kadarı zarfın içinde olmalı
SUPPORT_DEPTH_TOL = 0.08  # |taban derinliği - düzlem tahmini| / görüntünün derinlik aralığı
DEPTH_TOL = 0.25          # kitaplık parçalarının ortanca derinlik farkı / görüntünün derinlik aralığı
# İkinci kademe: zarfın içinde daha az ama düzlemle çok iyi uyuşuyorsa (masanın örtülü köşesindeki laptop).
SUPPORT_MIN_WEAK = 0.3
TOP_SLICE = 0.35
SURFACE_BANDS = ((0.0, TOP_SLICE), (0.30, 0.70), (0.50, 0.90), (0.60, 1.0))
MIN_PLANE_POINTS = 50
MIN_SURFACE_FRAC = 0.20   # tüm maske içindeki pay (oda1'de tabla yalnızca %21)
MIN_DEPTH_SPAN = 1e-6
MIN_TABLE_SLOPE = 1e-9    # düz duvarda sayısal yuvarlama pozitif eğim üretebilir
MIN_WALL_BAND_FRAC = 0.50  # gürültülü bir üst bandı duvar saymamak için
MIN_VISIBLE_FRAC = 0.50    # duvar dışındaki piksellerin en az yarısı
MIN_TABLE_FRAC = 0.12      # küçük bir masa ucu duvarı ana çapa yapmasın
CONTACT_MIN = 0.3         # destek zinciri: taban sütunlarının en az bu kadarı bölgeye değmeli
CONTACT_JUMP = 0.05       # tabandan temasa giden yolda 3 px'lik adımda izin verilen en büyük derinlik sıçraması / aralık
CONTACT_TOTAL = 0.12      # taban ile temas noktası arasındaki toplam derinlik farkı / aralık
CONTACT_REACH = 0.07      # taban ile destek arasındaki en büyük boşluk / görüntü yüksekliği (tespit edilmeyen kâğıt vb.)


def _object_mask(obj: Box, shape: tuple[int, int]) -> np.ndarray:
    """Nesnenin maskesi; yoksa kutusundan dikdörtgen maske."""
    if obj.mask is not None:
        return obj.mask
    m = np.zeros(shape, dtype=bool)
    h, w = shape
    m[max(0, int(obj.y1)):min(h, int(obj.y2)), max(0, int(obj.x1)):min(w, int(obj.x2))] = True
    return m


def base_points(obj_mask: np.ndarray, margin: float = 0.1, inset: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Nesnenin tabanı: her sütundaki en alt pikselin 'inset' kadar içi (kenar pikseli karışık derinlik taşır).
    Kenarlardaki sütunlar (margin) atlanır: yuvarlak kenarlarda en alt nokta yanıltıcıdır.
    Dönen: (satırlar, sütunlar)."""
    h, w = obj_mask.shape
    cols = np.flatnonzero(obj_mask.any(axis=0))
    if cols.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)
    cut = int(cols.size * margin)
    if cols.size - 2 * cut > 0:
        cols = cols[cut:cols.size - cut]
    bottom = h - 1 - np.argmax(obj_mask[::-1, cols], axis=0)
    top = np.argmax(obj_mask[:, cols], axis=0)
    rows = np.maximum(bottom - inset, top)
    return rows, cols


def convex_hull(points: np.ndarray) -> np.ndarray:
    """2B dış bükey zarf (Andrew'un monoton zinciri). points: (N, 2) [x, y]. Saat yönünün tersine köşeler."""
    pts = np.unique(points, axis=0)
    if len(pts) < 3:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def inside_hull(hull: np.ndarray, xs: np.ndarray, ys: np.ndarray, pad: float = 0.0) -> np.ndarray:
    """Noktalar dış bükey çokgenin içinde mi (kenarlardan 'pad' piksel tolerans)?"""
    if len(hull) < 3:
        return np.zeros(xs.shape, dtype=bool)
    inside = np.ones(xs.shape, dtype=bool)
    for (x0, y0), (x1, y1) in zip(hull, np.roll(hull, -1, axis=0)):
        ex, ey = x1 - x0, y1 - y0
        length = max(np.hypot(ex, ey), 1e-9)
        # saat yönünün tersine köşelerde iç taraf: çapraz çarpım >= 0 (y aşağı bakan eksende de tutarlı)
        inside &= (ex * (ys - y0) - ey * (xs - x0)) / length >= -pad
    return inside


def _mask_outline(mask: np.ndarray) -> np.ndarray:
    """Zarf için yeterli: her satırın en sol/en sağ ve her sütunun en üst/en alt pikseli."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    left = np.argmax(mask[rows], axis=1)
    right = mask.shape[1] - 1 - np.argmax(mask[rows, ::-1], axis=1)
    top = np.argmax(mask[:, cols], axis=0)
    bottom = mask.shape[0] - 1 - np.argmax(mask[::-1, cols], axis=0)
    xs = np.concatenate([left, right, cols, cols])
    ys = np.concatenate([rows, rows, top, bottom])
    return np.stack([xs, ys], axis=1)


def fit_plane(depth: np.ndarray, mask: np.ndarray, max_points: int = 20000, keep: float = 0.7) -> np.ndarray | None:
    """Maskedeki piksellere d = a·x + b·y + c uydur. Aykırıları (ayaklar, üstteki eşyalar) atmak için:
    uydur, en iyi 'keep' oranını tut, tekrar uydur. Dönen: [a, b, c]."""
    return _fit_points(depth, *np.nonzero(mask), max_points, keep)


def _fit_points(
    depth: np.ndarray, ys: np.ndarray, xs: np.ndarray, max_points: int = 20000, keep: float = 0.7,
) -> np.ndarray | None:
    """Bant başına yeniden tam boy maske oluşturmadan aynı düzlem hesabını yap."""
    if xs.size < MIN_PLANE_POINTS:
        return None
    if xs.size > max_points:
        idx = np.linspace(0, xs.size - 1, max_points).astype(int)
        xs, ys = xs[idx], ys[idx]
    A = np.stack([xs, ys, np.ones_like(xs)], axis=1).astype(np.float64)
    d = depth[ys, xs].astype(np.float64)
    coef, _, rank, _ = np.linalg.lstsq(A, d, rcond=None)
    if rank < 3:  # tek satır veya sütun eğimi belirlemeye yetmez
        return None
    for _ in range(2):
        res = np.abs(A @ coef - d)
        good = res <= np.quantile(res, keep)
        coef, _, rank, _ = np.linalg.lstsq(A[good], d[good], rcond=None)
        if rank < 3:
            return None
    return coef


def is_horizontal_plane(plane: np.ndarray, shape: tuple[int, int], span: float) -> bool:
    """Alçak ve çapraz açılarda x eğimi büyük olabilir. Yalnızca y yönünü kullan."""
    return bool(span <= MIN_DEPTH_SPAN or plane[1] * shape[0] / span > MIN_TABLE_SLOPE)


def _surface_fit(
    depth: np.ndarray, ys: np.ndarray, xs: np.ndarray, span: float,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """İlk geçerli düzlem ve piksel seçimi. Seçim None ise özgün maskeyi koru.
    Duvar kanıtı var ama tabla yoksa seçim tümüyle boş olur."""
    if ys.size < MIN_PLANE_POINTS:
        return None, None
    # Bantlar piksel sayısına göre değil, maskenin dikey uzunluğuna göre. Aksi halde oda1'de
    # geniş halı (74 bin piksel) dar tablayı (21 bin piksel) daha ilk bantta bastırır.
    height = ys[-1] - ys[0]
    wall = None
    for start, end in SURFACE_BANDS:
        lo = np.searchsorted(ys, ys[0] + start * height)
        hi = np.searchsorted(ys, ys[0] + end * height, side="right")
        rows, cols = ys[lo:hi], xs[lo:hi]
        if wall is not None:
            keep = ~wall[lo:hi]
            rows, cols = rows[keep], cols[keep]
        plane = _fit_points(depth, rows, cols)
        if plane is None:
            continue
        predicted = plane[0] * xs + plane[1] * ys + plane[2]
        fits = np.abs(depth[ys, xs] - predicted) <= SUPPORT_DEPTH_TOL * span
        if not is_horizontal_plane(plane, depth.shape, span):
            # Geçiş bandında duvar ile tabla arasındaki derinlik basamağı sahte bir pozitif
            # eğim üretebilir. Üstteki duvara uyan pikselleri alt bantlara taşıma.
            if start == 0 and fits[lo:hi].mean() >= MIN_WALL_BAND_FRAC:
                wall = fits
            continue
        if wall is not None:
            fits &= ~wall
        count = np.count_nonzero(fits)
        if count >= MIN_SURFACE_FRAC * ys.size:
            return plane, fits
        if wall is not None and count >= MIN_TABLE_FRAC * ys.size:
            remaining = ys.size - np.count_nonzero(wall)
            if count >= MIN_VISIBLE_FRAC * remaining:
                return plane, fits
    return None, np.zeros_like(wall) if wall is not None else None


def surface_mask(anchor: Box, depth: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
    """Yatay düzlem bulunamazsa yalnızca doğrulanmış duvarda desteği boşalt."""
    if depth is None or anchor.mask is None:
        return anchor.mask, None
    ys, xs = np.nonzero(anchor.mask)
    plane, fits = _surface_fit(depth, ys, xs, _depth_span(depth))
    if fits is None:
        return anchor.mask, None
    surface = np.zeros_like(anchor.mask)
    surface[ys[fits], xs[fits]] = True
    return surface, plane


def support_score(obj: Box, anchor: Box, depth: np.ndarray | None = None) -> float:
    """obj, anchor'ın yüzeyinde duruyor mu? 0-1 (taban noktalarının zarf içindeki oranı). Değilse 0.
    Çapa maskesi yoksa 0."""
    if anchor.mask is None or obj.h == 0 or not anchor.mask.any():
        return 0.0
    return _support_on_surface(obj, anchor, depth, _surface_hull(anchor, depth))


def _surface_hull(anchor: Box, depth: np.ndarray | None) -> tuple[np.ndarray | None, np.ndarray]:
    """Çapanın yüzey düzlemi ve yüzeyin dış bükey zarfı. support_chain bunu bir kez hesaplar, her turda kullanır."""
    surface, plane = surface_mask(anchor, depth)
    return plane, convex_hull(_mask_outline(surface))


def _support_on_surface(
    obj: Box, anchor: Box, depth: np.ndarray | None, surface_hull: tuple[np.ndarray | None, np.ndarray]
) -> float:
    """support_score'un çekirdeği: düzlem ve zarf önceden hesaplanmış. Çapa maskesi dolu olmalı."""
    if obj.h == 0:
        return 0.0
    om = _object_mask(obj, anchor.mask.shape)
    rows, cols = base_points(om)
    if rows.size == 0:
        return 0.0
    plane, hull = surface_hull
    pad = 0.01 * max(anchor.w, anchor.h)
    frac = float(inside_hull(hull, cols.astype(float), rows.astype(float), pad).mean())
    if frac < SUPPORT_MIN_WEAK:
        return 0.0
    if depth is None:
        return frac if frac >= SUPPORT_MIN else 0.0
    if plane is None:
        # Derinlik var ama yatay düzlem yok: maske halı, duvar veya gövde olabilir. Kararı VLM'e bırak.
        return 0.0
    predicted = plane[0] * cols + plane[1] * rows + plane[2]
    residual = float(np.median(np.abs(depth[rows, cols] - predicted)))
    tol = SUPPORT_DEPTH_TOL * _depth_span(depth)
    if frac >= SUPPORT_MIN and residual <= tol:
        return frac
    if frac >= SUPPORT_MIN_WEAK and residual <= tol / 2:
        return frac
    return 0.0


def _depth_span(depth: np.ndarray) -> float:
    lo, hi = np.percentile(depth, [2, 98])
    return max(float(hi - lo), MIN_DEPTH_SPAN)


def contact_score(obj: Box, region: np.ndarray, depth: np.ndarray | None = None) -> float:
    """Yerel temas: nesnenin tabanının altında (kısa bir boşlukla) 'region'a ait piksel var mı, ve aradaki
    yolda derinlik SÜREKLİ mi? Aynı yüzeyde derinlik pürüzsüz değişir; başka bir yüzeye geçişte (örtülme
    sınırı) Depth Anything'de keskin sıçrama olur. Düzlem varsaymaz: dağınık masa yüzeyi düzlemsel değildir.
    0-1 (temas eden taban sütunlarının oranı)."""
    if obj.h == 0 or not region.any():
        return 0.0
    h = region.shape[0]
    om = _object_mask(obj, region.shape)
    rows, cols = base_points(om)
    if rows.size == 0:
        return 0.0
    other = region & ~om  # nesnenin kendi pikselleri kendisine destek olamaz
    reach = max(4, int(0.3 * obj.h), int(CONTACT_REACH * h))
    first = np.full(rows.shape, -1)
    for k in range(1, reach + 1):
        rr = np.minimum(rows + k, h - 1)
        hit = (first < 0) & other[rr, cols]
        first[hit] = rr[hit]
    touching = first >= 0
    frac = float(touching.mean())
    if frac < CONTACT_MIN:
        return 0.0
    if depth is None:
        return frac
    rt, ct, ft = rows[touching], cols[touching], first[touching]
    span = _depth_span(depth)
    # Toplam fark: taban ile temas noktası.
    if float(np.median(np.abs(depth[ft, ct] - depth[rt, ct]))) > CONTACT_TOTAL * span:
        return 0.0
    # Yol üzerindeki en büyük sıçrama (3 px adımla), sütun başına; sütunların ortancası.
    step = 3
    max_jump = np.zeros(rt.shape, dtype=np.float32)
    for k in range(0, reach, step):
        y0 = np.minimum(rt + k, ft)
        y1 = np.minimum(rt + k + step, ft)
        active = y1 > y0
        if not active.any():
            break
        jump = np.abs(depth[y1, ct] - depth[y0, ct])
        max_jump = np.where(active, np.maximum(max_jump, jump), max_jump)
    if float(np.median(max_jump)) > CONTACT_JUMP * span:
        return 0.0
    return frac


def support_chain(anchor: Box, others: list[Box], depth: np.ndarray | None = None, rounds: int = 3) -> np.ndarray:
    """Çapanın destek bölgesi: maskesi + üstünde duranlar + onların üstünde/dibinde duranlar...
    Masanın arka kenarı eşyalarla örtülüyse maske kısa kalır; zincir onu eşyalar üzerinden uzatır.
    others: çapa olmayan maskeli tespitler (klavye, kitap, şişe, takip edilen eşyalar)."""
    surface, plane = surface_mask(anchor, depth)
    region = surface.copy()  # ayaklar hariç: zincir zeminden başlamasın
    # Yüzey, düzlem ve zarf turdan tura değişmez: bir kez hesapla (önceden her eşya için yeniden hesaplanıyordu).
    has_mask = anchor.mask is not None and anchor.mask.any()
    surface_hull = (plane, convex_hull(_mask_outline(surface))) if has_mask else None
    pending = [o for o in others if o.mask is not None and o.mask.shape == region.shape]
    for _ in range(rounds):
        added = []
        for o in pending:
            on_surface = has_mask and _support_on_surface(o, anchor, depth, surface_hull) >= SUPPORT_MIN_WEAK
            if on_surface or contact_score(o, region, depth) >= CONTACT_MIN:
                added.append(o)
        if not added:
            break
        for o in added:
            region |= o.mask
        pending = [o for o in pending if all(o is not a for a in added)]
    return region


def boxes_overlap(a: Box, b: Box, min_frac: float = 0.1) -> bool:
    """Aynı nesnenin parçaları mı? Kutular küçüğün alanının min_frac'ı kadar örtüşüyorsa, ya da kesişip
    dikeyde büyük ölçüde hizalıysa (yan yana iki yarı: kenarda az örtüşür; masa4'te %7)."""
    xo, yo = x_overlap(a, b), y_overlap(a, b)
    if xo <= 0 or yo <= 0:
        return False
    if xo * yo >= min_frac * max(min(a.w * a.h, b.w * b.h), 1e-6):
        return True
    return yo >= 0.6 * max(min(a.h, b.h), 1e-6)


def merge_parts(main: Box, parts: list[Box], depth: np.ndarray | None = None) -> Box:
    """Aynı nesnenin parçalarını birleştir: YOLOE büyük bir masayı bazen 2-3 örtüşen tespit olarak verir
    (geniş fotoğraflarda sol/sağ yarı). 'main' ile (dolaylı olarak) örtüşen parçalar birleşir; ayrı duranlar
    (aynı sınıftan ikinci bir masa, 'desk' diye tespit edilen sehpa) birleşmez. Derinlik alanları sıfırlanır;
    çağıran yeniden hesaplamalı (with_depth)."""
    return merge_parts_indices(main, parts, depth)[0]


def merge_parts_indices(main: Box, parts: list[Box], depth: np.ndarray | None = None) -> tuple[Box, list[int]]:
    """Ana parçayı değiştirmeden birleştir. İndeksler yalnızca 'parts' içinde, artan sırada."""
    boxes = [main, *parts]
    _, merged, taken = _merge_candidates(boxes, list(range(len(boxes))), depth, reselect=False)
    return merged, [i - 1 for i in taken]


def select_anchor_parts(
    boxes: list[Box], confidences: dict[int, float], depth: np.ndarray | None = None, *, shelf: bool = False,
) -> tuple[int, Box, list[int]]:
    """Tek kayıtlı çapa için ana tespiti seç ve örtüşen parçaları birleştir.
    Güven sözlüğünün anahtarları, dönen ana indeks ve ek parçaların indeksleri 'boxes' içindedir."""
    if not confidences:
        raise ValueError("En az bir çapa adayı gerekli")
    order = sorted(confidences, key=lambda i: (-confidences[i], i))
    return _merge_candidates(boxes, order, depth, reselect=True, shelf=shelf)


def _shelf_depth_matches(part: Box, merged: Box, depth: np.ndarray | None, span: float | None) -> bool:
    """Derin raflarda tek düzlem aranmaz. Her adayı güncel birleşik maskeyle karşılaştır."""
    if depth is None or span is None or part.mask is None or merged.mask is None:
        return True
    if not part.mask.any() or not merged.mask.any():
        return True
    diff = abs(float(np.median(depth[part.mask])) - float(np.median(depth[merged.mask])))
    return diff <= DEPTH_TOL * span


def _merge_candidates(
    boxes: list[Box], order: list[int], depth: np.ndarray | None, *, reselect: bool, shelf: bool = False,
) -> tuple[int, Box, list[int]]:
    main, *rest = order
    if not rest:
        return main, boxes[main], []
    plane = span = None
    candidates = order if reselect else order[:1]
    if shelf:
        span = _depth_span(depth) if depth is not None else None
    elif depth is not None and any(boxes[i].mask is not None for i in candidates):
        span = _depth_span(depth)
        for pos, i in enumerate(candidates):
            if boxes[i].mask is None:
                continue
            plane = _surface_fit(depth, *np.nonzero(boxes[i].mask), span)[0]
            if plane is not None:
                # Önceki adaylar geçersizdi. Onları yeniden masaya katma.
                main, rest = i, order[pos + 1:]
                break
        if plane is None:
            # Konum ve VLM için kutuyu koru, düzlem kanıtı olmadan maskeyi büyütme.
            return main, boxes[main], []
    merged = boxes[main]
    taken: list[int] = []
    changed = True
    while changed:
        changed = False
        for j in list(rest):
            p = boxes[j]
            if not boxes_overlap(merged, p):
                continue
            compatible = (_shelf_depth_matches(p, merged, depth, span) if shelf
                          else _coplanar(p, merged, plane, depth, span=span))
            if compatible:
                mask = merged.mask | p.mask if merged.mask is not None and p.mask is not None else merged.mask
                merged = Box(min(merged.x1, p.x1), min(merged.y1, p.y1), max(merged.x2, p.x2), max(merged.y2, p.y2),
                             mask=mask)
                rest.remove(j)
                taken.append(j)
                changed = True
    return main, merged, sorted(taken)


def _coplanar(part: Box, merged: Box, plane, depth, *, span: float | None = None) -> bool:
    """Parçanın yeni pikselleri ana parçanın düzlemine uyuyor mu? Aynı masanın iki yarısı aynı düzlemdedir;
    masanın arkasıyla birlikte sehpayı kapsayan bir 'desk' tespiti uymaz (oda2'de birleşip yüzeyi bozuyordu)."""
    if plane is None or part.mask is None or merged.mask is None:
        return True
    new = part.mask & ~merged.mask
    ys, xs = np.nonzero(new)
    if ys.size < MIN_PLANE_POINTS:
        return True
    if span is None:
        span = _depth_span(depth)
    res = np.median(np.abs(depth[ys, xs] - (plane[0] * xs + plane[1] * ys + plane[2])))
    if res > SUPPORT_DEPTH_TOL * span:
        return False
    # Tabla ile kesişen duvarın ortanca hatası küçük olabilir. Yeni bölgenin kendisinde de
    # yatay bir yüzey ara, ortak pikseller duvara masa görünümü vermesin.
    return _surface_fit(depth, ys, xs, span)[0] is not None


def relation(
    obj: Box, anchor: Box, depth: np.ndarray | None = None, shelf: bool = False
) -> tuple[Relation, float] | None:
    """obj'nin anchor'a göre ilişkisi ve 0-1 arası güven skoru. İlişki yoksa None.
    depth: görüntünün derinlik haritası (temas noktası kuralı için). shelf: çapa kitaplıksa
    "üstünde" denmez (raftaki kitap kitaplığın maskesine basar ama "içinde"dir; bunu inside_shelf ele alır)."""
    if obj.w == 0 or anchor.w == 0:
        return None

    # Maskeli yol: temas noktası. Derinliği kendi içinde yerel olarak kontrol eder.
    if anchor.mask is not None and not shelf:
        surface_hull = _surface_hull(anchor, depth) if anchor.mask.any() else (None, np.empty((0, 2)))
        score = _support_on_surface(obj, anchor, depth, surface_hull)
        if score > 0:
            return Relation.on, score
        # Masadaki bir şeye dayanıyor (klavyenin arkasındaki laptop). Zincir masanın düzleminden başlar:
        # derinlik varken düzlem yoksa maskeye temas da masayı kanıtlamaz.
        if anchor.support is not None and (depth is None or surface_hull[0] is not None):
            score = contact_score(obj, anchor.support, depth)
            if score > 0:
                return Relation.on, 0.8 * score

    if not depth_compatible(obj, anchor):
        return None

    xo = x_overlap(obj, anchor) / obj.w  # nesnenin ne kadarı çapanın hizasında

    # Üstünde: nesnenin tabanı çapanın üst bandında, gövdesi çapanın üstünde.
    top_band_low = anchor.y1 - 0.05 * anchor.h
    top_band_high = anchor.y1 + 0.6 * anchor.h
    if anchor.mask is None and not shelf and xo >= 0.6 and top_band_low <= obj.y2 <= top_band_high \
            and obj.cy < anchor.cy:
        return Relation.on, min(1.0, xo)

    # Altında: nesne çapanın alt yarısında, hizasında ve tamamen içinde değil.
    if xo >= 0.5 and obj.y1 >= anchor.cy and obj.y2 <= anchor.y2 + 0.1 * anchor.h:
        return Relation.under, 0.6 * xo

    # Yanında: dikeyde örtüşüyor, yatayda aradaki boşluk küçük.
    gap = max(anchor.x1 - obj.x2, obj.x1 - anchor.x2, 0.0)
    yo = y_overlap(obj, anchor) / max(obj.h, 1e-6)
    if yo >= 0.3 and gap <= 0.5 * max(obj.w, 0.25 * anchor.w):
        return Relation.next_to, 0.5 + 0.5 * min(1.0, yo)

    return None


def surface_undecided(obj: Box, anchor: Box, depth: np.ndarray | None) -> bool:
    """Eşya 2B'de çapanın maskesinde duruyor görünüyor ama derinlikte yatay düzlem kanıtı yok mu?
    Bu durumda "üstünde" kanıtlanamadığı gibi "altında" ya da "yanında" demek de yanlış olabilir."""
    if depth is None or anchor.mask is None or surface_mask(anchor, depth)[1] is not None:
        return False
    if support_score(obj, anchor) > 0:
        return True
    return anchor.support is not None and contact_score(obj, anchor.support, depth) > 0


def on_verified_surface(obj: Box, anchors: Iterable[Box], depth: np.ndarray | None) -> bool:
    """Eşya, derinlik düzlemi veya destek zinciriyle doğrulanmış biçimde bu yüzeylerden birinin üstünde mi?
    Maskesiz kutu kuralı ve derinliksiz 2B örtüşme kanıt sayılmaz."""
    if depth is None:
        return False
    for anchor in anchors:
        if anchor.mask is None:
            continue
        # Ucuz ön eleme: raf dolusu kitapta masaya hiç yaklaşmayan her kutu için düzlemi yeniden hesaplama.
        region = anchor.support if anchor.support is not None else anchor.mask
        reach = max(4, int(0.3 * obj.h), int(CONTACT_REACH * region.shape[0]))
        window = region[max(0, int(obj.y1)):max(0, int(obj.y2) + reach + 1),
                        max(0, int(obj.x1)):max(0, int(obj.x2) + 1)]
        if not window.any():
            continue
        found = relation(obj, anchor, depth)
        if found is not None and found[0] == Relation.on:
            return True
    return False


def vlm_candidate(obj: Box, anchor: Box, min_overlap: float = 0.3) -> bool:
    """Geometri 'üstünde' demediyse VLM'e sormaya değer mi? Eşya 2B'de çapanın kutusuyla belirgin örtüşüyorsa
    (yakın çekim, yatık açı, kadrajdan kesilmiş taban: geometrinin zayıf olduğu durumlar). Uzaktaki eşya için
    sormayız: VLM çağrısı birkaç saniye sürer ve yanlış 'evet' riski taşır."""
    if obj.w == 0 or obj.h == 0:
        return False
    inside_center = anchor.x1 <= obj.cx <= anchor.x2 and anchor.y1 <= obj.cy <= anchor.y2
    overlap = x_overlap(obj, anchor) * y_overlap(obj, anchor) / (obj.w * obj.h)
    return inside_center or overlap >= min_overlap


PRIORITY = {Relation.on: 0, Relation.inside: 0, Relation.under: 1, Relation.next_to: 2, Relation.near: 3}


def best_anchor(
    obj: Box, anchors: dict[int, Box], depth: np.ndarray | None = None, shelves: set[int] = frozenset()
) -> tuple[int, Relation, float] | None:
    """En anlamlı çapayı seç: önce ilişki türü önceliği, sonra güven."""
    found = []
    for anchor_id, box in anchors.items():
        r = relation(obj, box, depth, shelf=anchor_id in shelves)
        if r:
            found.append((PRIORITY[r[0]], -r[1], anchor_id, r[0], r[1]))
    if not found:
        return None
    _, _, anchor_id, rel, conf = min(found)
    return anchor_id, rel, conf


def neighbors(
    obj: Box, anchors: dict[int, Box], exclude: int | None = None, depth: np.ndarray | None = None,
    shelves: set[int] = frozenset(),
) -> list[int]:
    """'Sandalyenin yanında' gibi ikincil bilgiler için yanındaki çapalar.
    shelves: kitaplık çapaları; best_anchor'daki gibi relation'a shelf=True geçilir."""
    out = []
    for anchor_id, box in anchors.items():
        if anchor_id == exclude:
            continue
        r = relation(obj, box, depth, shelf=anchor_id in shelves)
        if r and r[0] == Relation.next_to:
            out.append(anchor_id)
    return out


def shelf_looks_cropped(box: Box, image_size: tuple[int, int]) -> bool:
    """Yakın çekimde yalnızca kitaplığın üst kısmı tespit edilmiş olabilir mi?"""
    w, h = image_size
    if w <= 0 or h <= 0:
        return False
    return box.y1 <= 0.05 * h and box.w >= 0.60 * w and box.y2 <= 0.68 * h


def prefer_wider_shelf(current: Box, candidate: Box) -> bool:
    """Hem alan hem yükseklik %15'ten fazla artmalı."""
    # Tam sınırda 100 * 1.15 aşağı yuvarlanıp 115'i kabul etmesin.
    return (
        candidate.w * candidate.h > current.w * current.h * 115 / 100
        and candidate.h > current.h * 115 / 100
    )


def stands_on(obj: Box, furniture: Box) -> bool:
    """Eşyanın alt orta noktası mobilyanın kutusunda mı? Kaba bir eleme sorusudur, konum kararı vermez."""
    return furniture.x1 <= obj.cx <= furniture.x2 and furniture.y1 - 0.1 * furniture.h <= obj.y2 <= furniture.y2


def stands_before(obj: Box, furniture: Box) -> bool:
    """Nesne mobilyanın önünde mi: ortası onun hizasında, gövdesi mobilyayla örtüşüyor ve kameraya daha yakın basıyor."""
    return furniture.x1 <= obj.cx <= furniture.x2 and obj.y1 < furniture.y2 < obj.y2


def is_headboard(chair: Box, bed: Box) -> bool:
    """Sandalye sanılan kutu yatağın başlığı mı? Başlık yatağın üst kenarında biter ve neredeyse onun kadar geniştir.
    169 karede başlıklar yatağın en az 0,91'i, yatağın arkasındaki gerçek sandalyeler en çok 0,45'i kadar genişti."""
    if not chair.w or not chair.h or not bed.w:
        return False
    return (
        chair.w >= 0.7 * bed.w and x_overlap(chair, bed) >= 0.8 * chair.w
        and -0.15 <= (chair.y2 - bed.y1) / chair.h <= 0.35
    )


def furniture_under_tv(tv: Box, candidates: list[Box]) -> list[int]:
    """Televizyonu taşıyan mobilya olabilecek kutuların sıraları.
    TV ünitesi kendi adıyla neredeyse hiç tespit edilmiyor, ama yeri bellidir: televizyonun hemen altında başlar,
    onu enlemesine taşır ve aşağı doğru sürer. Yakın çekimde televizyonun ayakları ünitenin içine taşar, bu yüzden
    üst kenar televizyonun alt yarısında da başlayabilir."""
    if not tv.w or not tv.h:
        return []
    return [
        i for i, box in enumerate(candidates)
        if x_overlap(tv, box) > 0.6 * tv.w and box.w > 0.8 * tv.w
        and tv.y1 + 0.5 * tv.h < box.y1 < tv.y2 + 0.35 * tv.h
        and box.y2 > tv.y2 + 0.15 * tv.h
    ]


def is_shelf(levels: int | None) -> bool:
    """Çapa kitaplık mı? Eski kayıtlardaki 0 veya negatif raf sayısı kitaplık sayılmaz."""
    return levels is not None and levels >= 1


def is_edge_clipped(box: Box, img_h: float, margin: float = 0.02) -> bool:
    """Kutu görüntünün üst veya alt kenarına değiyor mu? Kadrajdan kesilen kitaplıkta raf katı sayılamaz."""
    return img_h > 0 and (box.y1 <= margin * img_h or box.y2 >= (1 - margin) * img_h)


def inside_shelf(obj: Box, shelf: Box) -> bool:
    return (
        x_overlap(obj, shelf) / max(obj.w, 1e-6) >= 0.7
        and shelf.y1 <= obj.cy <= shelf.y2
        and depth_compatible(obj, shelf, tol=0.35)
    )


def shelf_level(obj: Box, shelf: Box, levels: int) -> int:
    """Kitaplığı eşit katlara böl. 1 = en alt raf. Nesnenin tabanına bakar."""
    if levels < 1:
        raise ValueError("levels >= 1 olmalı")
    rel = (shelf.y2 - obj.y2) / max(shelf.h, 1e-6)  # 0 = en alt, 1 = en üst
    rel = min(max(rel, 0.0), 0.999)
    return int(rel * levels) + 1


def shelf_band_boxes(shelf: Box, levels: int, pad_frac: float = 0.08) -> list[tuple[int, Box]]:
    """Alttan başlayarak raf şeritlerini çıkar. Dikey pay kitaplığın dışına taşmaz."""
    if levels < 1:
        raise ValueError("levels >= 1 olmalı")
    height = shelf.h / levels
    pad = height * pad_frac
    bands = []
    for level in range(1, levels + 1):
        top = max(shelf.y1, shelf.y2 - level * height - pad)
        bottom = min(shelf.y2, shelf.y2 - (level - 1) * height + pad)
        bands.append((level, Box(shelf.x1, top, shelf.x2, bottom)))
    return bands


def merge_book_regions(boxes: list[Box], gap_frac: float = 0.25) -> list[Box]:
    """Komşuluğu kapsayıcı kutudan değil, özgün kutu çiftlerinden hesapla."""
    def adjacent(a: Box, b: Box) -> bool:
        gap = gap_frac * max(min(a.w, a.h), min(b.w, b.h))
        dx = max(a.x1 - b.x2, b.x1 - a.x2, 0.0)
        dy = max(a.y1 - b.y2, b.y1 - a.y2, 0.0)
        return max(dx, dy) <= gap

    remaining = set(range(len(boxes)))
    regions = []
    while remaining:
        pending = [remaining.pop()]
        group = []
        while pending:
            box = boxes[pending.pop()]
            group.append(box)
            connected = {i for i in remaining if adjacent(box, boxes[i])}
            remaining -= connected
            pending.extend(connected)
        regions.append(Box(min(b.x1 for b in group), min(b.y1 for b in group),
                           max(b.x2 for b in group), max(b.y2 for b in group)))
    return sorted(regions, key=lambda b: (b.y1, b.x1, b.y2, b.x2))


def count_books(boxes: list[Box]) -> int:
    """Kutulardaki ayrı kitap sayısı. Aynı kitabın ikinci kutusu ve birden çok kitabı saran "books" kutusu sayılmaz."""
    distinct: list[Box] = []
    for box in sorted(boxes, key=lambda b: b.w * b.h):
        if any(box_iou(box, other) >= SAME_OBJECT_IOU for other in distinct):
            continue
        inner = sum(box.x1 <= o.cx <= box.x2 and box.y1 <= o.cy <= box.y2 for o in distinct)
        if inner < 2:
            distinct.append(box)
    return len(distinct)


def stack_order(boxes: list[Box]) -> list[int]:
    """Üst üste duran kutuları üstten alta sırala. Dönen liste: indeksler, ilk eleman en üstteki."""
    return sorted(range(len(boxes)), key=lambda i: boxes[i].cy)


def group_stacks(boxes: list[Box], min_x_overlap: float = 0.5) -> list[list[int]]:
    """Dikeyde hizalı ve birbirine değen kitapları yığınlara ayır."""
    order = sorted(range(len(boxes)), key=lambda i: boxes[i].cy)
    stacks: list[list[int]] = []
    for i in order:
        b = boxes[i]
        placed = False
        for s in stacks:
            top = boxes[s[-1]]
            aligned = x_overlap(b, top) / max(min(b.w, top.w), 1e-6) >= min_x_overlap
            touching = b.y1 - top.y2 <= 0.3 * max(b.h, top.h)
            if aligned and touching:
                s.append(i)
                placed = True
                break
        if not placed:
            stacks.append([i])
    return stacks


RELATION_TR = {
    Relation.on: "{a} üstünde",
    Relation.under: "{a} altında",
    Relation.next_to: "{a} yanında",
    Relation.inside: "{a} içinde",
    Relation.near: "{a} yakınında",
}


# "Zemin üstünde" denmez. Çapayı kullanıcı yeniden adlandırdıysa genel kural geçerlidir.
_SURFACE_TR = {"zemin": "yerde", "duvar rafı": "duvar rafında"}


def surface_phrase(rel: Relation | None, anchor_name: str | None) -> str | None:
    """Zemin ve duvar rafının üstündeki eşya için doğal söyleyiş, diğer yerlerde None."""
    return _SURFACE_TR.get(" ".join(normalize(anchor_name).split())) if rel == Relation.on and anchor_name else None


def describe(rel: Relation | None, anchor_name: str | None, detail: dict | None = None) -> str:
    """Veritabanı kaydını LLM'e verilecek kısa, belirsizliği olmayan Türkçe olguya çevir."""
    detail = detail or {}
    parts = []
    shelf = detail.get("shelf_level")
    if rel and anchor_name:
        if shelf and rel == Relation.inside:  # "kitaplık, alttan 1. raf" ("kitaplık içinde" demeye gerek yok)
            parts.append(f"{anchor_name}, alttan {shelf}. raf")
            shelf = None
        else:
            parts.append(surface_phrase(rel, anchor_name) or RELATION_TR[rel].format(a=anchor_name))
    if shelf:
        parts.append(f"alttan {shelf}. raf")
    if "stack_position" in detail and "stack_size" in detail:
        pos, size = detail["stack_position"], detail["stack_size"]
        # "4 kitaplık yığın" demiyoruz: "kitaplık" raf dolabı ile karışıyor.
        if pos == size:
            parts.append(f"{size} kitaptan oluşan yığının en altında")
        elif pos == 1:
            parts.append(f"{size} kitaptan oluşan yığının en üstünde")
        else:
            parts.append(f"{size} kitaptan oluşan yığında üstten {pos}. sırada")
    if detail.get("neighbors"):
        parts.append(", ".join(detail["neighbors"]) + " yanında")
    return ", ".join(parts) if parts else "konumu belirsiz"

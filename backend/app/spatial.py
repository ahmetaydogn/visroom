"""Konum ilişkisi kuralları. Saf Python: GPU veya veritabanı gerektirmez, test edilebilir.

Koordinatlar piksel cinsinden, görüntü ekseni: y aşağı doğru artar.
Derinlik (depth) verilirse Depth Anything'in göreli derinliği kullanılır: büyük değer = yakın.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Relation


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    depth: float | None = None  # kutudaki ortanca göreli derinlik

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


def depth_compatible(a: Box, b: Box, tol: float = 0.25) -> bool:
    """İki kutu derinlikte birbirine yakın mı? Derinlik yoksa evet say."""
    if a.depth is None or b.depth is None:
        return True
    scale = max(abs(a.depth), abs(b.depth), 1e-6)
    return abs(a.depth - b.depth) / scale <= tol


def relation(obj: Box, anchor: Box) -> tuple[Relation, float] | None:
    """obj'nin anchor'a göre ilişkisi ve 0-1 arası güven skoru. İlişki yoksa None."""
    if obj.w == 0 or anchor.w == 0 or not depth_compatible(obj, anchor):
        return None

    xo = x_overlap(obj, anchor) / obj.w  # nesnenin ne kadarı çapanın hizasında

    # Üstünde: nesnenin tabanı çapanın üst bandında, gövdesi çapanın üstünde.
    top_band_low = anchor.y1 - 0.05 * anchor.h
    top_band_high = anchor.y1 + 0.6 * anchor.h
    if xo >= 0.6 and top_band_low <= obj.y2 <= top_band_high and obj.cy < anchor.cy:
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


PRIORITY = {Relation.on: 0, Relation.inside: 0, Relation.under: 1, Relation.next_to: 2, Relation.near: 3}


def best_anchor(obj: Box, anchors: dict[int, Box]) -> tuple[int, Relation, float] | None:
    """En anlamlı çapayı seç: önce ilişki türü önceliği, sonra güven."""
    found = []
    for anchor_id, box in anchors.items():
        r = relation(obj, box)
        if r:
            found.append((PRIORITY[r[0]], -r[1], anchor_id, r[0], r[1]))
    if not found:
        return None
    _, _, anchor_id, rel, conf = min(found)
    return anchor_id, rel, conf


def neighbors(obj: Box, anchors: dict[int, Box], exclude: int | None = None) -> list[int]:
    """'Sandalyenin yanında' gibi ikincil bilgiler için yanındaki çapalar."""
    out = []
    for anchor_id, box in anchors.items():
        if anchor_id == exclude:
            continue
        r = relation(obj, box)
        if r and r[0] == Relation.next_to:
            out.append(anchor_id)
    return out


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


def describe(rel: Relation | None, anchor_name: str | None, detail: dict | None = None) -> str:
    """Veritabanı kaydını LLM'e verilecek kısa Türkçe olguya çevir."""
    detail = detail or {}
    parts = []
    if rel and anchor_name:
        parts.append(RELATION_TR[rel].format(a=anchor_name))
    if "shelf_level" in detail:
        parts.append(f"alttan {detail['shelf_level']}. rafta")
    if "stack_position" in detail and "stack_size" in detail:
        pos, size = detail["stack_position"], detail["stack_size"]
        if pos == size:
            parts.append(f"{size} kitaplık yığının en altında")
        elif pos == 1:
            parts.append(f"{size} kitaplık yığının en üstünde")
        else:
            parts.append(f"{size} kitaplık yığında üstten {pos}.")
    if detail.get("neighbors"):
        parts.append(", ".join(detail["neighbors"]) + " yanında")
    return ", ".join(parts) if parts else "konumu belirsiz"

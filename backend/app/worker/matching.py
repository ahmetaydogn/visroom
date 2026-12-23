"""Tespit edilen kutuları çapalara ve kayıtlı eşyalara eşleştirme. Saf Python, test edilebilir."""

from __future__ import annotations


def stack_matches_room(member_ids: list[int], room_id: int | None, last_rooms: dict[int, int] | None) -> bool:
    """Tek odada (None) eski sayım yeterli. Çok odada bilinmeyenler de çoğunluk hesabına dahildir."""
    if last_rooms is None:
        return True
    return room_id is not None and sum(last_rooms.get(i) == room_id for i in member_ids) * 2 > len(member_ids)


def cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    if na == 0 or nb == 0:  # yönü olmayan vektör hiçbir şeye benzemez
        return 1.0
    return 1.0 - dot / (na * nb)


def assign_greedy(
    costs: dict[tuple[int, int], float], max_cost: float, conflicts: dict[int, set[int]] | None = None,
) -> dict[int, int]:
    """costs[(sol, sag)] -> en düşük maliyetliden başlayarak birebir eşleştir.
    Dönen: {sol: sag}. max_cost üstü eşleşmeler alınmaz. Eşit maliyette küçük (sol, sag) önce: sonuç giriş
    sırasına bağlı değildir. conflicts[sag]: aynı fiziksel nesneye ait diğer sağ öğeler, birlikte tükenir."""
    used_left, used_right, out = set(), set(), {}
    for (left, right), cost in sorted(costs.items(), key=lambda kv: (kv[1], kv[0])):
        if cost > max_cost or left in used_left or right in used_right:
            continue
        out[left] = right
        used_left.add(left)
        used_right.add(right)
        used_right.update((conflicts or {}).get(right, ()))
    return out


def item_costs(
    det_embeddings: dict[int, list[float]],
    item_refs: dict[int, list[list[float]]],
) -> dict[tuple[int, int], float]:
    """(eşya, tespit) maliyeti = eşyanın referanslarına en yakın kosinüs mesafesi."""
    costs = {}
    for item_id, refs in item_refs.items():
        for det_id, emb in det_embeddings.items():
            if refs:
                costs[(item_id, det_id)] = min(cosine_distance(r, emb) for r in refs)
    return costs


def compatible_item_costs(
    det_embeddings: dict[int, list[float]],
    det_prompts: dict[int, str],
    item_refs: dict[int, list[list[float]]],
    item_prompts: dict[int, set[str]],
) -> dict[tuple[int, int], float]:
    """item_costs gibi, ama yalnızca tespitin istemi eşyanın istemlerinden biriyse çift matrise girer.
    "thermos, bottle" ile "water bottle, bottle" böylece aynı "bottle" tespiti için tek matriste yarışır."""
    costs = {}
    for item_id, refs in item_refs.items():
        compatible = {d: e for d, e in det_embeddings.items() if det_prompts[d] in item_prompts[item_id]}
        costs.update(item_costs(compatible, {item_id: refs}))
    return costs

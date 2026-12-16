"""Tespit edilen kutuları çapalara ve kayıtlı eşyalara eşleştirme. Saf Python, test edilebilir."""

from __future__ import annotations


def cosine_distance(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return 1.0 - dot / max(na * nb, 1e-9)


def assign_greedy(costs: dict[tuple[int, int], float], max_cost: float) -> dict[int, int]:
    """costs[(sol, sag)] -> en düşük maliyetliden başlayarak birebir eşleştir.
    Dönen: {sol: sag}. max_cost üstü eşleşmeler alınmaz."""
    used_left, used_right, out = set(), set(), {}
    for (left, right), cost in sorted(costs.items(), key=lambda kv: kv[1]):
        if cost > max_cost or left in used_left or right in used_right:
            continue
        out[left] = right
        used_left.add(left)
        used_right.add(right)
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

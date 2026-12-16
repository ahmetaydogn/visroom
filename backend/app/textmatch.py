"""Sorudaki eşya adını bulmak için basit Türkçe eşleştirme. Saf Python, test edilebilir."""

import re
import unicodedata

_TR = str.maketrans({"I": "ı", "İ": "i"})


def normalize(text: str) -> str:
    text = text.translate(_TR).lower()
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"[^\wçğıöşü ]+", " ", text)


def tokens(text: str) -> list[str]:
    return [t for t in normalize(text).split() if t]


_SOFTEN = {"k": "ğ", "t": "d", "p": "b", "ç": "c"}


def stems(word: str) -> list[str]:
    """Türkçe ünsüz yumuşaması: 'kitaplık' -> 'kitaplığın', 'koltuk' -> 'koltuğun'."""
    out = [word]
    if word and word[-1] in _SOFTEN:
        out.append(word[:-1] + _SOFTEN[word[-1]])
    return out


def name_score(question_tokens: list[str], name: str) -> float:
    """Ad içindeki kelimelerin kaçı soruda geçiyor. Türkçe ekler için önek eşleşmesi:
    'termos' -> 'termosum', 'kardeşler' -> 'kardeşlerin'."""
    name_tokens = [t for t in tokens(name) if len(t) >= 3]
    if not name_tokens:
        return 0.0
    hit = sum(any(q.startswith(st) for q in question_tokens for st in stems(n)) for n in name_tokens)
    return hit / len(name_tokens)


def find_items(question: str, items: list[tuple[int, list[str]]], min_score: float = 0.5) -> list[int]:
    """items: (item_id, [ad, takma adlar...]). En iyi eşleşenleri döndür."""
    q = tokens(question)
    scored = []
    for item_id, names in items:
        best = max((name_score(q, n) for n in names), default=0.0)
        if best >= min_score:
            scored.append((best, item_id))
    if not scored:
        return []
    top = max(s for s, _ in scored)
    return [i for s, i in sorted(scored, reverse=True) if s == top]


# Öncelik sırası önemli: "kitaplığın en alt rafında" -> inside (alt değil).
_RELATION_WORDS = [
    ("raf", "inside"),
    ("için", "inside"),
    ("üst", "on"),
    ("alt", "under"),
    ("yan", "next_to"),
    ("yakın", "near"),
]


def parse_relation(text: str) -> str | None:
    """'masamın üstünde' -> 'on', 'en alt rafında' -> 'inside'."""
    toks = tokens(text)
    for stem, rel in _RELATION_WORDS:
        if any(t.startswith(stem) for t in toks):
            return rel
    return None


def parse_shelf_level(text: str, levels: int | None) -> int | None:
    """Raf katını alttan sayarak döndür: 'en alt raf' -> 1, 'en üst raf' -> levels, 'alttan 2. raf' -> 2,
    'üstten 2. raf' -> levels - 1. Raf geçmiyorsa None."""
    toks = tokens(text)
    if not any(t.startswith("raf") for t in toks):
        return None
    norm = " ".join(toks)
    if "en alt" in norm:
        return 1
    if "en üst" in norm and levels:
        return levels
    m = re.search(r"(\d+)", text)
    if m:
        n = int(m.group(1))
        if "üstten" in toks and levels:
            return max(1, levels - n + 1)
        return n
    return None

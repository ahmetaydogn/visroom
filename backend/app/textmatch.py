"""Sorudaki eşya adını bulmak için basit Türkçe eşleştirme. Saf Python, test edilebilir."""

import re
import unicodedata
from difflib import SequenceMatcher

_TR = str.maketrans({"I": "ı", "İ": "i"})


def normalize(text: str) -> str:
    text = text.translate(_TR).lower()
    text = unicodedata.normalize("NFC", text)
    return re.sub(r"[^\wçğıöşü ]+", " ", text)


def tokens(text: str) -> list[str]:
    return [t for t in normalize(text).split() if t]


_SPINE_FOLD = str.maketrans("çğıöşü", "cgiosu")


def _fold_spine(text: str) -> list[str]:
    return normalize(text).translate(_SPINE_FOLD).split()


def match_spine_titles(
    raw_titles: list[str], catalog: list[tuple[int, list[str]]], min_ratio: float = 0.72,
) -> list[int]:
    """Sırtları okuma sırasında eşleştir. Aynı kitabın takma adları birbirine rakip olmaz."""
    choices = []
    for item_id, names in catalog:
        for name in names:
            words = _fold_spine(name)
            title = " ".join(words)
            if len(title) >= 2:
                choices.append((item_id, title, sorted(words)))

    matched = []
    for raw in raw_titles:
        words = _fold_spine(raw)
        title = " ".join(words)
        if len(title) < 2:
            continue
        ordered = sorted(words)
        scores: dict[int, float] = {}
        for item_id, name, name_words in choices:
            if ordered == name_words:
                score = 1.0
            else:
                matcher = SequenceMatcher(None, title, name)
                score = matcher.ratio()
                # OCR başlığın önüne veya arkasına yazar ve yayınevi ekleyebilir.
                k = len(name_words)
                if len(words) > k and len(name) >= 4:
                    threshold = max(min_ratio, 0.90) if k == 1 else min_ratio
                    for start in range(len(words) - k + 1):
                        matcher.set_seq1(" ".join(words[start:start + k]))
                        ratio = matcher.ratio()
                        if ratio >= threshold:
                            score = max(score, ratio)
            if score >= min_ratio:
                scores[item_id] = max(scores.get(item_id, 0.0), score)

        if not scores:
            continue
        ranked = sorted(scores, key=scores.get, reverse=True)
        winner = ranked[0]
        if len(ranked) > 1 and scores[winner] - scores[ranked[1]] < 0.05:
            continue
        if winner not in matched:
            matched.append(winner)
    return matched


_SOFTEN = {"k": "ğ", "t": "d", "p": "b", "ç": "c"}


_POSSESSIVE = ("sı", "si", "su", "sü")
_VOWELS = "aeıioöuü"


def stems(word: str) -> list[str]:
    """Kayıtlı addan, cümlede geçebilecek gövdeler.
    Ünsüz yumuşaması: 'kitaplık' -> 'kitaplığın', 'koltuk' -> 'koltuğun'.
    Tamlama eki: 'çalışma masası' -> 'masamın' ('masa'), 'oyun kumandası' -> 'kumandam'."""
    out = [word]
    if word and word[-1] in _SOFTEN:
        out.append(word[:-1] + _SOFTEN[word[-1]])
    if len(word) >= 5 and word.endswith(_POSSESSIVE):
        out.append(word[:-2])  # masası -> masa
    elif len(word) >= 5 and word[-1] in "ıiuü" and word[-2] not in _VOWELS:
        base = word[:-1]  # kitabı -> kitab -> kitap
        out.append(base)
        hard = {v: k for k, v in _SOFTEN.items()}
        if base[-1] in hard:
            out.append(base[:-1] + hard[base[-1]])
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
            scored.append((best, first_mention(q, names), item_id))
    if not scored:
        return []
    top = max(s for s, _, _ in scored)
    # Eşit puanda cümlede önce geçen önce: "masamın üstünde, sandalyenin yanında" -> masa, sandalye.
    return [i for s, pos, i in sorted(scored, key=lambda t: (-t[0], t[1])) if s == top]


def first_mention(question_tokens: list[str], names: list[str]) -> int:
    """Adın soruda ilk geçtiği kelimenin sırası (geçmiyorsa çok büyük)."""
    pos = [
        k for n in names for t in tokens(n) if len(t) >= 3
        for k, q in enumerate(question_tokens) if any(q.startswith(st) for st in stems(t))
    ]
    return min(pos, default=10**6)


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


_ORDINALS = {
    "ilk": 1, "birinci": 1, "ikinci": 2, "üçüncü": 3, "dördüncü": 4, "beşinci": 5,
    "altıncı": 6, "yedinci": 7, "sekizinci": 8, "dokuzuncu": 9, "onuncu": 10,
}


def parse_shelf_level(text: str, levels: int | None) -> int | None:
    """Raf katını alttan sayarak döndür: 'en alt raf' -> 1, 'en üst raf' -> levels, 'alttan 2. raf' -> 2,
    'üstten 2. raf' -> levels - 1. Raf geçmiyorsa None."""
    toks = tokens(text)
    if not any(t.startswith("raf") for t in toks):
        return None
    norm = " ".join(toks)
    # "Üstten altıncı" içindeki "en alt" ayrı bir sözcükle başlamaz.
    if re.search(r"\ben alt", norm):
        return 1
    if levels and re.search(r"\ben üst", norm):
        return levels
    m = re.search(r"(\d+)", text)
    if m:
        n = int(m.group(1))
    else:
        n = next((value for t in toks for word, value in _ORDINALS.items() if t.startswith(word)), None)
        if n is None:
            return None
    if "üstten" in toks and levels:
        return max(1, levels - n + 1)
    return n


def prompt_list(text: str) -> list[str]:
    """'bottle, plastic bottle' -> ['bottle', 'plastic bottle']. Bir eşyanın/çapanın tespit istemleri.
    Eşanlamlılar önemli: YOLOE'de 'water bottle' 3/6 fotoğrafta, 'bottle' 6/6'da buluyor."""
    out: list[str] = []
    for part in text.split(","):
        p = " ".join(part.strip().lower().split())
        if p and p not in out:
            out.append(p)
    return out

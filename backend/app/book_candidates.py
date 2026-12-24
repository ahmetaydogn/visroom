"""Raf okumasından doğrulanabilir kitap önerileri çıkar. Ağ ve veritabanı kullanmaz."""

import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

from .textmatch import spine_key

MAX_LINES = 300
# Raf katı özgün fotoğrafta bundan alçaksa sırtlar okunmuyor ve model gerçek kitap adları uyduruyor. Aynı salon
# fotoğrafı küçültülerek ölçüldü: 1037 px'te emin olunanların %91'i, 675 px'te %82'si, 495 px'te %70'i doğruydu.
MIN_BAND_HEIGHT = 600
# Üstü veya altı kesik kitaplıkta kaç katın göründüğü bilinmez: iki katlık yakın çekim de kayıtlı kat sayısına bölünür
# ve bantlar olduğundan alçak çıkar. Orada ölçü genişliktir (aynı fotoğrafta 600 px'lik kat 1583 px genişliğe denkti).
MIN_CLIPPED_WIDTH = 1600
BOOK_PROMPT = (
    "The numbered lines are raw OCR readings of book spines from one photo of a home bookshelf, mostly Turkish. "
    "Make a clean list of the distinct books. Rules: merge readings of the same book; keep separate volumes "
    "separate (1, 2, I, II); put the author apart from the title when both were read; drop readings that are "
    "not a book title: medicine or product boxes, publisher or series names, an author name alone, cut fragments; "
    "never add a book that was not read and never replace a reading with a different title. The only change you "
    "may make is letter case: write titles and authors in normal title case, not in capitals, with correct Turkish "
    "letters (I becomes ı, İ becomes i) and foreign words in their own spelling. A subtitle or a part name of a "
    "book that is already listed is not a separate book. If a reading looks garbled or you are unsure it is a "
    'real title, set "sure" to false. Return ONLY JSON: {"books": [{"title": "...", "author": "... or null", '
    '"lines": [numbers used], "sure": true or false}]}'
)


@dataclass(frozen=True)
class SpineLine:
    text: str
    anchor_id: int
    shelf_level: int | None
    bbox: list[float]
    confidence: float

    @property
    def readable(self) -> bool:
        x1, y1, x2, y2 = self.bbox
        clipped = self.shelf_level is None  # kesik kitaplıkta kat yazılmaz
        return y2 - y1 >= MIN_BAND_HEIGHT or (clipped and x2 - x1 >= MIN_CLIPPED_WIDTH)


def book_prompt(lines: list[SpineLine]) -> str:
    # Okumanın içindeki satır sonları numaralandırmayı değiştirmesin.
    numbered = [f"{i}. {_clean_text(line.text)}" for i, line in enumerate(lines[:MAX_LINES])]
    return "\n".join([BOOK_PROMPT, *numbered])


@dataclass
class _Book:
    title: str
    author: str | None
    sure: bool
    indices: set[int]

    def candidate(self, key: str, lines: list[SpineLine], seen_at: datetime) -> dict:
        sources = [lines[i] for i in sorted(self.indices)]
        # Farklı video karelerinin kutularını birleştirme. En güvenli bandı olduğu gibi tut.
        best = max(sources, key=lambda line: line.confidence)
        same_anchor = all(line.anchor_id == best.anchor_id for line in sources)
        same_level = same_anchor and all(line.shelf_level == best.shelf_level for line in sources)
        readable = any(line.readable for line in sources)
        return {
            "key": key, "title": self.title, "author": self.author, "sure": self.sure and readable, "readable": readable,
            "anchor_id": best.anchor_id if same_anchor else None,
            "shelf_level": best.shelf_level if same_level else None,
            "bbox": best.bbox if same_anchor else None, "confidence": best.confidence, "seen_at": seen_at.isoformat(),
        }


def _clean_text(value: str) -> str:
    # PostgreSQL JSON içinde NUL veya eşleşmemiş vekil karakter saklayamaz.
    return " ".join("".join(c if c.isprintable() else " " for c in value).split())


def parse_book_candidates(text: str, lines: list[SpineLine], seen_at: datetime) -> list[dict]:
    """Bozuk yanıt ValueError üretir. Geçerli listedeki dayanaksız başlıkları tek tek ele."""
    if not isinstance(text, str):
        raise ValueError("Kitap listesi metin olmalı.")
    # Modeller JSON'u kod bloğuna sarabiliyor veya önüne bir cümle yazabiliyor. Liste geçerli yanıt değildir.
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or "[" in text[:start]:
        raise ValueError("Kitap listesinde JSON nesnesi yok.")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict) or not isinstance(data.get("books"), list):
        raise ValueError("Kitap listesi eksik.")
    groups: dict[str, list[_Book]] = {}
    books: list[_Book] = []
    malformed = 0
    for row in data["books"]:
        if (not isinstance(row, dict) or not isinstance(row.get("title"), str)
                or not isinstance(row.get("sure"), bool) or not isinstance(row.get("lines"), list)
                or not isinstance(row.get("author"), str | None)):
            malformed += 1
            continue
        indices = row["lines"]
        if not indices or any(type(i) is not int or not 0 <= i < min(len(lines), MAX_LINES) for i in indices):
            continue
        title = _clean_text(row["title"])
        author = _clean_text(row.get("author") or "") or None
        key = spine_key(title)
        source = Counter(word for i in set(indices) for word in spine_key(lines[i].text).split())
        if not key or len(title) > 200 or Counter(key.split()) - source:
            continue
        group = groups.setdefault(key, [])
        match = next((book for book in group if not author or not book.author
                      or spine_key(book.author) == spine_key(author)), None)
        if match is None:
            book = _Book(title, author, row["sure"], set(indices))
            books.append(book)
            group.append(book)
        else:
            match.author = match.author or author
            match.sure |= row["sure"]
            match.indices.update(indices)
    if malformed and malformed == len(data["books"]):
        raise ValueError("Kitap kayıtları beklenen biçimde değil.")
    return [book.candidate(f"book-{i}", lines, seen_at) for i, book in enumerate(books, 1)]

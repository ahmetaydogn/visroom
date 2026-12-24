"""Eşya, çapa ve konum cümleleri için Türkçe ayrıştırma. Saf Python, test edilebilir."""

import re
import unicodedata
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache

# Türkçe büyük harfler ve şapkalı ünlüler: "kâğıt" ile "kağıt" aynı yazım sayılır.
_TR = str.maketrans("IİÂâÎîÛû", "ıiaaiiuu")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(_TR).lower()
    return re.sub(r"[^\wçğıöşü ]+", " ", text)


def tokens(text: str) -> list[str]:
    return normalize(text).split()


def book_prompt(prompt: str) -> bool:
    """Kitap sözcüğünü tek başına ara. Örneğin 'open notebook' bir defterdir."""
    return not {"book", "books"}.isdisjoint(tokens(prompt))


def name_key(text: str) -> str:
    """Aynı adın farklı yazımları için ortak anahtar: ' İnce  Memed ' ve 'ince memed' eşittir."""
    return " ".join(tokens(text))


_SPINE_FOLD = str.maketrans("çğıöşü", "cgiosu")


def _fold_spine(text: str) -> list[str]:
    return normalize(text).translate(_SPINE_FOLD).split()


def spine_key(text: str) -> str:
    """Adayları birebir karşılaştırırken yabancı başlıklardaki aksanları da katla."""
    plain = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    return " ".join(_fold_spine(plain))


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
        # Tam başlık varken "Dune" yalnızca "Dune Mesihi"nin bir parçasına uyduğu için rakip olmaz.
        # Başlıkların bütün olarak benzerliği yine yarışır.
        exact_title = any(ordered == name_words for _, _, name_words in choices)
        scores: dict[int, float] = {}
        for item_id, name, name_words in choices:
            if ordered == name_words:
                score = 1.0
            else:
                matcher = SequenceMatcher(None, title, name)
                score = matcher.ratio()
                # OCR başlığın önüne veya arkasına yazar ve yayınevi ekleyebilir.
                k = len(name_words)
                if not exact_title and len(words) > k and len(name) >= 4:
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


# --- ad eşleştirme ---

_SOFTEN = {"k": "ğ", "t": "d", "p": "b", "ç": "c"}
_HARDEN = {soft: hard for hard, soft in _SOFTEN.items()}
_POSSESSIVE = ("sı", "si", "su", "sü")
_VOWELS = "aeıioöuü"
# İki harfli "TV" ve "PC" addır, bunlar değildir.
_FUNCTION_WORDS = frozenset("ve de da bu şu ki mi mı mu mü en ne ya".split())


def _fold(word: str) -> str:
    """normalize 'IKEA'yı 'ıkea' yapar. Yalnızca karşılaştırırken ı ve i eşit sayılır."""
    return word.replace("ı", "i")


def _inflections() -> tuple[re.Pattern[str], re.Pattern[str]]:
    """Ünsüzle ve ünlüyle biten gövdelere gelebilen çekim ekleri (ı -> i katlanmış).
    Sıra: çoğul + iyelik + hal + ki. Yapım ekleri (-lık, -cı, -sız, -l) bilerek yoktur."""
    v = "[iuü]"
    locative = "(?:d|(?<=[fstkçşhpbdg])t)[ae]n?"  # kitapta, masada; "bal" -> "balta" değil
    case = f"(?:{v}n?|[ae]|{locative}|l[ae])"
    case_after_3rd = f"(?:n{v}n?|n[ae]|nd[ae]n?|yl[ae])"  # masası-nda, kitabı-nı
    case_after_vowel = f"(?:y{v}|y[ae]|{locative}|n{v}n|yl[ae])"
    person = f"[mn](?:{v}z)?{case}?"  # masa-m, masa-mız-ın
    after_consonant = f"(?:{case}|{v}{person}|{v}{case_after_3rd}?)"
    plural = f"l[ae]r{after_consonant}?"
    ki = f"(?:(?<=[dt][ae]|[iuü]n)ki(?:l[ae]r{case}?|{case_after_3rd})?)?"
    return (
        re.compile(f"(?:{plural}|{after_consonant}){ki}"),
        re.compile(f"(?:{plural}|{case_after_vowel}|{person}|s{v}{case_after_3rd}?){ki}"),
    )


_AFTER_CONSONANT, _AFTER_VOWEL = _inflections()


def stems(word: str) -> list[str]:
    """Kayıtlı addan, cümlede geçebilecek gövdeler.
    Ünsüz yumuşaması: 'kitaplık' -> 'kitaplığın', 'koltuk' -> 'koltuğun'.
    Tamlama eki: 'çalışma masası' -> 'masamın' ('masa'), 'oyun kumandası' -> 'kumandam'.
    Kısaltılan gövde en az 4 harflidir: 'saksı' -> 'sak' ve 'tepsi' -> 'tep' üretilmez."""
    out = [word]
    if word and word[-1] in _SOFTEN:
        out.append(word[:-1] + _SOFTEN[word[-1]])
    if len(word) >= 5 and word[-1] in "ıiuü" and word[-2] not in _VOWELS:
        # "termosu" iki türlü bölünebilir (termos-u, termo-su). İkisi de denenir.
        if len(word) >= 6 and word.endswith(_POSSESSIVE):
            out.append(word[:-2])  # masası -> masa
        base = word[:-1]  # kitabı -> kitab -> kitap
        out.append(base)
        if base[-1] in _HARDEN:
            out.append(base[:-1] + _HARDEN[base[-1]])
    return out


@lru_cache(maxsize=4096)
def _folded_stems(word: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_fold(s) for s in stems(word)))


def _is_inflected(word: str, stem: str) -> bool:
    """Sözcük, gövdenin çekim eki almış hali mi? İkisi de _fold'dan geçmiş olmalı."""
    endings = _AFTER_VOWEL if stem[-1] in _VOWELS else _AFTER_CONSONANT
    return word.startswith(stem) and endings.fullmatch(word, len(stem)) is not None


def _matches(word: str, name_token: str) -> bool:
    """Cümledeki sözcük, addaki sözcüğün kendisi veya çekimli hali mi? 'kalemliğim' 'kalem' değildir."""
    word = _fold(word)
    if len(name_token) < 3:  # "TV", "PC": "ev" -> "evet" olmasın diye önek aranmaz
        return word == _fold(name_token)
    for stem in _folded_stems(name_token):
        if word == stem or _is_inflected(word, stem):
            return True
    return False


def _split(text: str) -> tuple[list[str], frozenset[int]]:
    """Belirteçler ve kesme işaretinden sonraki çekim eklerinin sıraları: "TV'nin" -> ['tv', 'nin'], {1}."""
    words: list[str] = []
    suffixes = set()
    before = ""
    for part in re.split(r"['’‘´`]", text):
        found = tokens(part)
        if found and words and before[-1:].isalnum() and part[:1].isalnum():
            if _is_inflected(_fold(words[-1] + found[0]), _fold(words[-1])):
                suffixes.add(len(words))
        words += found
        before = part
    return words, frozenset(suffixes)


def _meaningful(word: str) -> bool:
    return len(word) >= 3 or (len(word) == 2 and word not in _FUNCTION_WORDS)


@lru_cache(maxsize=4096)
def _name_tokens(name: str) -> tuple[str, ...]:
    words, suffixes = _split(name)
    return tuple(w for i, w in enumerate(words) if i not in suffixes and _meaningful(w))


def name_score(question_tokens: Sequence[str], name: str) -> float:
    """Addaki anlamlı sözcüklerin kaçı soruda geçiyor. Türkçe çekim ekleri kabul edilir:
    'termos' -> 'termosum', 'kardeşler' -> 'kardeşlerin'."""
    name_tokens = _name_tokens(name)
    if not name_tokens:
        return 0.0
    return sum(any(_matches(q, n) for q in question_tokens) for n in name_tokens) / len(name_tokens)


def _name_spans(words: Sequence[str], suffixes: Collection[int], name: str) -> list[tuple[int, int]]:
    """Adın tüm sözcüklerinin sırayla ve bitişik geçtiği [başlangıç, bitiş) aralıkları.
    Aradaki "ve" gibi işlev sözcükleri ve kesme işaretli ekler bitişikliği bozmaz."""
    parts = _name_tokens(name)
    spans = []
    for start in range(len(words) if parts else 0):
        k = start
        for n, part in enumerate(parts):
            while n and k < len(words) and words[k] and (k in suffixes or not _meaningful(words[k])):
                k += 1
            if k == len(words) or not _matches(words[k], part):
                break
            k += 1
        else:
            spans.append((start, k))
    return spans


def _covers(outer: tuple[int, int], inner: tuple[int, int]) -> bool:
    return outer != inner and outer[0] <= inner[0] and inner[1] <= outer[1]


def room_mentions(
    text: str, rooms: Iterable[tuple[int, str]], other_names: Iterable[str] = (),
) -> dict[int, frozenset[int]]:
    """Tam oda adlarını ve sözcük sıralarını bul. "Yatak" tek başına "yatak odası" sayılmaz.
    Daha uzun adın içindeki oda ayrı bir yer belirtmez. Aynı oda ayrıca söylenmiş olabilir."""
    words, suffixes = _split(text)
    candidates = []
    for room_id, name in rooms:
        parts = tokens(name)  # "oda 1" ile "oda 2" için kısa sözcükler de gereklidir.
        if not parts:
            continue
        for start in range(len(words) - len(parts) + 1):
            end = start + len(parts)
            if words[start:end - 1] == parts[:-1] and _matches(words[end - 1], parts[-1]):
                # "Oda" sözcüğünün kendi sonundaki "da" bir ek değildir.
                ending = words[end] if end in suffixes else words[end - 1].removeprefix(parts[-1])
                explicit = re.search(r"[dt][ae](?:ki)?$", ending) is not None
                candidates.append((room_id, (start, end), explicit))
    if not candidates:
        return {}
    protected = {span for name in other_names for span in _name_spans(words, suffixes, name)}
    found: dict[int, set[int]] = {}
    for room_id, span, explicit in candidates:
        if any(_covers(other, span) for _, other, _ in candidates):
            continue
        start, end = span
        # "Salon masası" mobilya, "salondaki masa" ise oda ve mobilyadır.
        if not explicit and any(_covers(other, span) for other in protected):
            continue
        found.setdefault(room_id, set()).update(range(start, end))
    return {key: frozenset(indices) for key, indices in found.items()}


def find_items(
    question: str, items: list[tuple[int, list[str]]], min_score: float = 0.5, *,
    exclude: Collection[int] = (), longest: bool = False,
) -> list[int]:
    """items: (item_id, [ad, takma adlar...]). En iyi eşleşenleri döndür.
    exclude: aranmayacak belirteç sıraları (ör. çapa sözcükleri).
    longest: "masa lambam" yalnızca "masa lambası" olsun, içindeki "masa" ayrıca eşleşmesin."""
    words, suffixes = _split(question)
    q = ["" if i in exclude else w for i, w in enumerate(words)]
    scored = []
    for item_id, names in items:
        best = max((name_score(q, n) for n in names), default=0.0)
        if best >= min_score:
            scored.append((best, first_mention(q, names), item_id))
    if not scored:
        return []
    top = max(s for s, _, _ in scored)
    # Eşit puanda cümlede önce geçen önce: "masamın üstünde, sandalyenin yanında" -> masa, sandalye.
    found = [i for s, pos, i in sorted(scored, key=lambda t: (-t[0], t[1])) if s == top]
    if not longest:
        return found
    spans = {i: [s for n in names for s in _name_spans(q, suffixes, n)] for i, names in items if i in found}
    every = {s for own in spans.values() for s in own}
    return [i for i in found if not spans[i] or any(not any(_covers(o, s) for o in every) for s in spans[i])]


def first_mention(question_tokens: Sequence[str], names: list[str]) -> int:
    """Adın soruda ilk geçtiği kelimenin sırası (geçmiyorsa çok büyük)."""
    pos = [
        k for n in names for t in _name_tokens(n)
        for k, q in enumerate(question_tokens) if _matches(q, t)
    ]
    return min(pos, default=10**6)


# --- konum ilişkisi ---

# Kök yerine açık biçimler: "için" -> içinde, "altın" -> altında, "yanlış" -> yanında olmasın.
# Öncelik sırası önemli: "kitaplığın en alt rafında" -> inside (alt değil).
_RELATION_FORMS = {
    "inside": """raf rafa rafı rafın rafta raftan raftaki rafında rafına rafından rafındaki rafının
        raflar raflara rafların raflarda raflardan raflardaki
        raflarında raflarına raflarından raflarındaki raflarının
        içinde içine içinden içindeki içerisinde içerisine içerisinden içerisindeki""",
    "on": "üstünde üstüne üstünden üstündeki üzerinde üzerine üzerinden üzerindeki",
    "under": "altında altına altından altındaki",
    "next_to": "yanında yanına yanından yanındaki",
    "near": "yakınında yakınına yakınından yakınındaki yakınlarında yakınlarına",
}
_RELATION_WORDS = {_fold(form): rel for rel, forms in _RELATION_FORMS.items() for form in forms.split()}
_DIRECT_RELATIONS = frozenset({"on", "inside", "under"})
# Rafı yalnızca adlandıran biçimler. Konumu ancak devamındaki sözcük belirler: "rafın yanında".
_SHELF_NOUNS = frozenset(map(_fold, "raf rafı rafın rafının raflar rafların raflarının".split()))
# -ın ile bitse de tamlayan olmayan sözcükler.
_NOT_GENITIVE = frozenset(map(_fold, "için bugün bütün uzun yakın yarın".split()))


def _relation_of(word: str) -> str | None:
    return _RELATION_WORDS.get(_fold(word))


def _is_genitive(word: str) -> bool:
    word = _fold(word)
    return len(word) >= 4 and word[-2:] in ("in", "un", "ün") and word not in _NOT_GENITIVE


def parse_relation(text: str) -> str | None:
    """'masamın üstünde' -> 'on', 'en alt rafında' -> 'inside'. Hangi çapaya ait olduğuna bakmaz."""
    found = {_relation_of(t) for t in tokens(text)}
    return next((rel for rel in _RELATION_FORMS if rel in found), None)


@dataclass(frozen=True)
class Placement:
    anchor_id: int
    relation: str
    neighbors: list[str]
    anchor_tokens: frozenset[int]  # tokens(text) sırasına göre çapaya ait sözcükler


@dataclass(frozen=True)
class _Mention:
    """Cümlede bir çapanın geçtiği yer. Aynı sözcüklere birden çok çapa uyabilir."""
    start: int
    end: int
    owners: tuple[tuple[int, str], ...]

    @property
    def positions(self) -> range:
        return range(self.start, self.end)


@dataclass(frozen=True)
class _Link:
    mention: _Mention
    relation: str
    modifier: bool  # "koltuğun yanındaki masa": asıl konumu değil, masayı niteler


def _anchor_mentions(
    words: Sequence[str], suffixes: Collection[int], anchors: Iterable[tuple[int, str]], ignore: Collection[int],
) -> list[_Mention]:
    found: dict[tuple[int, int], list[tuple[int, str]]] = {}
    for anchor_id, name in anchors:
        for span in _name_spans(words, suffixes, name):
            found.setdefault(span, []).append((anchor_id, name))
    return [
        _Mention(*span, tuple(owners)) for span, owners in sorted(found.items())
        if not any(_covers(other, span) for other in found) and not any(i in ignore for i in range(*span))
    ]


def _link_relations(words: Sequence[str], suffixes: Collection[int], mentions: list[_Mention]) -> list[_Link]:
    """Her ilişki sözcüğünü, önceki ilişkiden sonra gelen en yakın çapaya bağla."""
    links = []
    floor = 0  # Bundan önceki çapalar daha önceki bir ilişkiye aittir.
    for k, word in enumerate(words):
        relation = _relation_of(word)
        if relation is None or k < floor:
            continue
        shelf_noun = _fold(word) in _SHELF_NOUNS
        last = k
        target = next((m for m in mentions if k in m.positions), None)
        if target is not None:  # "IKEA rafında": ilişki sözcüğü çapanın adında
            if shelf_noun:
                continue
        else:
            if shelf_noun and _is_genitive(word) and k + 1 < len(words) and _relation_of(words[k + 1]):
                if _relation_of(words[k + 1]) != "on":
                    continue  # "rafın yanında" rafta demek değildir
                last = k + 1  # "ikinci rafının üstünde" o raftadır
            before = [m for m in mentions if floor <= m.start and m.end <= k]
            target = max(before, key=lambda m: m.end, default=None)
            # Arada başka bir tamlayan varsa ilişki kayıtsız bir eşyaya aittir: "masadaki kutunun içinde".
            if target and any(_is_genitive(words[i]) for i in range(target.end, k) if i not in suffixes):
                target = None
        floor = last + 1
        if target is not None:
            links.append(_Link(target, relation, words[last].endswith("ki")))
    return links


def _select_placement(words: Sequence[str], suffixes: Collection[int], mentions: list[_Mention]) -> Placement | None:
    links = _link_relations(words, suffixes, mentions)
    mains = [link for link in links if not link.modifier]
    if not mains or any(len(link.mention.owners) > 1 for link in mains):
        return None
    direct = [link for link in mains if link.relation in _DIRECT_RELATIONS]
    chosen = {(link.mention.owners[0][0], link.relation) for link in direct or mains}
    if len(chosen) != 1:  # "masanın üstünde, koltuğun altında"
        return None
    anchor_id, relation = chosen.pop()

    # Asıl konum belliyse yalnızca "yanında" denenler, değilse geçen diğer bütün çapalar komşudur.
    nearby = [link.mention for link in links if link.relation not in _DIRECT_RELATIONS] if direct else mentions
    neighbors: list[str] = []
    for mention in nearby:
        names = {name for _, name in mention.owners}
        if len(names) == 1 and all(owner_id != anchor_id for owner_id, _ in mention.owners):
            neighbors += names - set(neighbors)

    anchor_tokens = {i for link in links for i in link.mention.positions}
    for mention in mentions:
        # İlişkisiz ve yalın "masa", "masa lambam" gibi bir eşya adının başı olabilir. Çekimliyse çapadır.
        bare = {_fold(_name_tokens(name)[-1]) for _, name in mention.owners}
        if _fold(words[mention.end - 1]) not in bare or mention.end in suffixes:
            anchor_tokens.update(mention.positions)
    return Placement(anchor_id, relation, neighbors, frozenset(anchor_tokens))


def parse_placement(
    text: str, anchors: Sequence[tuple[int, str]], item_names: Sequence[str] = (), *, exclude: Collection[int] = (),
) -> Placement | None:
    """Cümledeki asıl çapayı, ilişkiyi ve komşuları bul. Belirsizse None: yanlış konum kaydedilmesin.
    'Termos koltuğun yanındaki masanın üstünde' -> masa, on, ['koltuk'].
    item_names verilirse 'masa lambam koltuğun yanında' içindeki 'masa' komşu sayılmaz."""
    words, suffixes = _split(text)
    # "Yatak odasındaki masanın yanında" derken yatak ayrıca komşu sayılmaz.
    for i in exclude:
        words[i] = ""
    mentions = _anchor_mentions(words, suffixes, anchors, ignore=())
    placement = _select_placement(words, suffixes, mentions)
    if placement is None:
        return None
    item_tokens = {
        i for name in item_names for span in _name_spans(words, suffixes, name)
        if placement.anchor_tokens.isdisjoint(range(*span)) for i in range(*span)
    }
    if not any(i in item_tokens for m in mentions for i in m.positions):
        return placement
    return _select_placement(words, suffixes, _anchor_mentions(words, suffixes, anchors, ignore=item_tokens))


# --- raf katı ---

_ORDINALS = {_fold(word): n for word, n in {
    "ilk": 1, "birinci": 1, "ikinci": 2, "üçüncü": 3, "dördüncü": 4, "beşinci": 5,
    "altıncı": 6, "yedinci": 7, "sekizinci": 8, "dokuzuncu": 9, "onuncu": 10,
}.items()}
_ORDINAL_SUFFIX = "[iuü]?nc[iuü]"
_NUMBER = re.compile(rf"(\d+)(?:{_ORDINAL_SUFFIX})?")  # "3", "3üncü"
_FROM_TOP = frozenset(map(_fold, ("üstten", "yukarıdan")))
_FROM_BOTTOM = frozenset(map(_fold, ("alttan", "aşağıdan")))


def _shelf_number(words: Sequence[str], raf: int) -> int | None:
    """Yalnızca raf sözcüğüne bitişik sayı: '1984 kitaplığın ikinci rafında' -> 2, 1984 değil."""
    k = raf - 1
    if k > 0 and re.fullmatch(_ORDINAL_SUFFIX, words[k]) and words[k - 1].isdecimal():
        k -= 1  # "2'nci raf"
    if k >= 0:
        if number := _NUMBER.fullmatch(words[k]):
            return int(number[1])
        if n := _ORDINALS.get(words[k]):
            return n + 10 if n < 10 and k > 0 and words[k - 1] == "on" else n
    if raf + 1 == len(words):
        return None
    after = words[raf + 1]
    if words[raf] == "raf":  # "raf 2"
        return int(after) if after.isdecimal() else None
    if words[raf] in ("rafin", "raflarin"):  # "rafların sekizincisinde"; "rafın ikinci kitabı" değil
        return next((n for word, n in _ORDINALS.items() if after != word and _matches(after, word)), None)
    return None


def _counts_from_top(words: Sequence[str], raf: int) -> bool:
    for word in [*reversed(words[:raf]), *words[raf + 1:]]:
        if word in _FROM_TOP:
            return True
        if word in _FROM_BOTTOM:
            return False
    return False


def parse_shelf_level(text: str, levels: int | None) -> int | None:
    """Raf katını alttan sayarak döndür: 'en alt raf' -> 1, 'en üst raf' -> levels, 'alttan 2. raf' -> 2,
    'üstten 2. raf' -> levels - 1. Raf geçmiyorsa, kat 1..levels dışındaysa veya üstten sayılıp
    raf sayısı bilinmiyorsa None."""
    words = [_fold(t) for t in tokens(text)]
    found: set[int | None] = set()
    for raf, word in enumerate(words):
        if not _matches(word, "raf"):
            continue
        level = _shelf_number(words, raf)
        edge = words[max(0, raf - 2):raf]
        if level is not None:
            if ("en", "üst") in zip(words, words[1:]):  # "en üst 2. raf": hangi yönden sayıldığı belirsiz
                level = None
            from_top = _counts_from_top(words, raf)
        elif edge in (["en", "alt"], ["en", "üst"]):
            level, from_top = 1, edge[1] == "üst"
        else:
            continue
        if level is not None and from_top:
            level = None if levels is None else levels - level + 1
        if level is not None and (level < 1 or (levels is not None and level > levels)):
            level = None
        found.add(level)
    return found.pop() if len(found) == 1 else None


def prompt_list(text: str) -> list[str]:
    """'bottle, plastic bottle' -> ['bottle', 'plastic bottle']. Bir eşyanın/çapanın tespit istemleri.
    Eşanlamlılar önemli: YOLOE'de 'water bottle' 3/6 fotoğrafta, 'bottle' 6/6'da buluyor."""
    out: list[str] = []
    for part in text.split(","):
        p = " ".join(part.strip().lower().split())
        if p and p not in out:
            out.append(p)
    return out

"""'Son görüldüğü yer', 'en sık görüldüğü yer' ve 'masanın üstünde ne var' sorguları, LLM'siz hazır yanıtlar."""

from __future__ import annotations

import re
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from sqlalchemy import Row, func, select
from sqlalchemy.orm import Session

from .config import get_settings
from .models import Anchor, Item, Observation, ObservationSource, Relation, Room, Sighting
from .spatial import RELATION_TR, describe, surface_phrase
from .textmatch import (
    find_items, name_key, name_score, normalize, parse_placement, parse_relation, parse_shelf_level, room_mentions, tokens,
)


KNOWN_LOCATION = Sighting.relation.is_not(None) & Sighting.anchor_id.is_not(None)
NEWEST_FIRST = (Sighting.seen_at.desc(), Sighting.id.desc())


def sighting_evidence_url(sighting_id: int | None, path: str | None) -> str | None:
    if sighting_id is None or not path:
        return None
    return f"/sightings/{sighting_id}/evidence"


@dataclass
class Place:
    text: str
    anchor_id: int | None
    seen_at: datetime | None = None
    count: int | None = None
    sighting_id: int | None = None
    evidence_path: str | None = None
    relation: Relation | None = None
    detail: dict | None = None
    anchor_name: str | None = None
    room_id: int | None = None
    room_name: str | None = None
    source: ObservationSource | None = None

    @property
    def shelf_level(self) -> int | None:
        return _shelf_of(self.detail)

    @property
    def title(self) -> str:
        return place_title(self.relation, self.anchor_name, self.detail)

    @property
    def evidence_url(self) -> str | None:
        return sighting_evidence_url(self.sighting_id, self.evidence_path)


def _located_sightings():
    """Oda çapadan, kaynak gözlemden gelir. Çapanın gömmesini okumayız."""
    return (
        select(Sighting, Anchor.name.label("anchor_name"), Anchor.room_id, Room.name.label("room_name"),
               Observation.source)
        .join(Anchor, Anchor.id == Sighting.anchor_id)
        .join(Room, Room.id == Anchor.room_id)
        .join(Observation, Observation.id == Sighting.observation_id)
        .where(KNOWN_LOCATION)
    )


def _place(row: Row) -> Place:
    s = row.Sighting
    return Place(
        describe(s.relation, row.anchor_name, s.detail), s.anchor_id, seen_at=s.seen_at,
        sighting_id=s.id, evidence_path=s.evidence_path, relation=s.relation, detail=s.detail,
        anchor_name=row.anchor_name, room_id=row.room_id, room_name=row.room_name, source=row.source,
    )


def recent_sightings(session: Session, item_id: int, limit: int, offset: int = 0) -> list[tuple[Sighting, Place]]:
    query = _located_sightings().where(Sighting.item_id == item_id).order_by(*NEWEST_FIRST).limit(limit).offset(offset)
    return [(row.Sighting, _place(row)) for row in session.execute(query)]


def last_seen(session: Session, item_id: int) -> Place | None:
    """Konumu belirsiz kayıtlar önceki doğru konumu gölgelemesin."""
    latest = recent_sightings(session, item_id, limit=1)
    return latest[0][1] if latest else None


def latest_rooms(session: Session, item_ids: Collection[int]) -> dict[int, int]:
    """Yalnızca istenen eşyaların son bilinen odalarını tek sorguyla getir."""
    ranked = (
        select(
            Sighting.item_id, Anchor.room_id,
            func.row_number().over(partition_by=Sighting.item_id, order_by=NEWEST_FIRST).label("rank"),
        )
        .join(Anchor, Anchor.id == Sighting.anchor_id)
        .where(KNOWN_LOCATION, Sighting.item_id.in_(item_ids))
        .subquery()
    )
    return dict(session.execute(select(ranked.c.item_id, ranked.c.room_id).where(ranked.c.rank == 1)).all())


def latest_by_item(session: Session) -> dict[int, tuple[Place, int]]:
    """Her eşyanın bilinen son konumu ve konum sayısı. Yalnızca ilk sıradaki kayıtların ayrıntılarını getir."""
    ranked = (
        select(
            Sighting.id, func.count().over(partition_by=Sighting.item_id).label("total"),
            func.row_number().over(partition_by=Sighting.item_id, order_by=NEWEST_FIRST).label("rank"),
        )
        .where(KNOWN_LOCATION)
        .subquery()
    )
    query = (
        _located_sightings().join(ranked, ranked.c.id == Sighting.id)
        .where(ranked.c.rank == 1).add_columns(ranked.c.total)
    )
    return {row.Sighting.item_id: (_place(row), row.total) for row in session.execute(query)}


def _shelf_of(detail: dict | None) -> int | None:
    value = (detail or {}).get("shelf_level")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def most_frequent(session: Session, item_id: int, limit: int = 3) -> list[Place]:
    """En sık görülen yerler: (çapa, ilişki, raf katı) üçlüsüne göre gruplanır; "alttan 1. raf" ile "alttan 3. raf"
    ayrı yerlerdir. Gruplama Python'da: JSON alanından okuma PostgreSQL (JSON) ve SQLite'ta farklı derlenir,
    bir eşyanın kayıt sayısı da küçüktür."""
    rows = session.execute(
        select(Sighting.anchor_id, Sighting.relation, Anchor.name, Sighting.detail, Sighting.seen_at,
               Anchor.room_id, Room.name)
        .outerjoin(Anchor, Anchor.id == Sighting.anchor_id)
        .outerjoin(Room, Room.id == Anchor.room_id)
        .where(Sighting.item_id == item_id, KNOWN_LOCATION)
    ).all()
    groups: dict[tuple, dict] = {}
    for anchor_id, rel, name, detail, seen_at, room_id, room_name in rows:
        shelf = _shelf_of(detail)
        g = groups.setdefault((anchor_id, rel, shelf), {
            "name": name, "n": 0, "last": None, "room_id": room_id, "room_name": room_name,
        })
        g["n"] += 1
        if seen_at is not None and (g["last"] is None or seen_at > g["last"]):
            g["last"] = seen_at
    ranked = sorted(
        groups.items(),
        key=lambda kv: (-kv[1]["n"], -(kv[1]["last"].timestamp() if kv[1]["last"] else 0.0)),
    )[:limit]
    return [
        Place(
            describe(rel, g["name"], {"shelf_level": shelf} if shelf else None),
            anchor_id, seen_at=g["last"], count=g["n"], anchor_name=g["name"], relation=rel,
            room_id=g["room_id"], room_name=g["room_name"], detail={"shelf_level": shelf},
        )
        for (anchor_id, rel, shelf), g in ranked
    ]


def local_time(dt: datetime, tz: str | None = None, now: datetime | None = None) -> str:
    """UTC kaydı kullanıcının saatine çevir ve göreli yaz: 'bugün 14:00', 'dün 09:30', '12.12.2026 20:15'."""
    zone = ZoneInfo(tz or get_settings().timezone)
    if dt.tzinfo is None:  # saat dilimsiz gelirse UTC kabul et
        dt = dt.replace(tzinfo=ZoneInfo("UTC"))
    local = dt.astimezone(zone)
    today = (now or datetime.now(zone)).astimezone(zone).date()
    days = (today - local.date()).days
    if days == 0:
        return f"bugün {local:%H:%M}"
    if days == 1:
        return f"dün {local:%H:%M}"
    return f"{local:%d.%m.%Y %H:%M}"


# --- LLM'siz hazır yanıt ---

_WHERE_WORDS = frozenset("nerede nerde neredeydi nerdeydi nerededir nerdedir".split())
_WHERE_PHRASE = re.compile(r"\b(?:ne|hangi) (?:tarafta|yerde)(?:yd[ıi]|d[ıi]r)?\b")  # "ne tarafta" = "nerede"
# "nereye koydum" son konumu sorar, "nereye koymalıyım" sormaz.
_PUT_WORDS = frozenset("koydum koyduk koymuştum koymuştuk bıraktım bıraktık bırakmıştım bırakmıştık".split())
# Son konumdan fazlasını isteyen sözcükler. Biri geçerse soru LLM'e kalır.
_COMPLEX_WORDS = frozenset("""
    sık çoğu çok hep her normalde bazen kez kere defa
    dün bugün yarın önce önceki önceden evvel evvelki geçen eskiden ilk sonra sabah öğlen akşam gece
    saat gün hafta ay yıl pazartesi salı çarşamba perşembe cuma cumartesi pazar
    ne neden niye niçin nasıl kim kime kimde hangi hangisi mı mi mu mü
    ve ile veya ya yahut yoksa ama fakat hem diğer başka hepsi bütün tüm
    değil olabilir olmalı koymalıyım
""".split())
# Ekleriyle birlikte aranan kökler: "geçmişi", "zamanlarda", "karşılaştırır mısın".
_COMPLEX_STEMS = ("çoğunluk", "geçmiş", "genel", "istatisti", "kaç", "karşılaştır", "kıyasla", "nereler", "sıklı",
                  "tarih", "zaman")


def _without_item_name(words: list[str], names: Collection[str]) -> list[str]:
    """Eşya adına ait sözcükleri at: "Suç ve Ceza nerede" iki eşya sorusu değildir."""
    in_names = {w for name in names for w in tokens(name)}
    rest = []
    for word in words:
        if any(name_score([word], name) for name in names):
            continue
        if word in in_names:  # addaki "ve" bir kez düşülür, "Suç ve Ceza ve telefon"daki ikincisi kalır
            in_names.discard(word)
            continue
        rest.append(word)
    return rest


def is_simple_location_question(question: str, item_names: Iterable[str] = ()) -> bool:
    """Soru yalnızca son konumu mu soruyor? "Termosum nerede?" ve "Cüzdanım?" evet, "Termosum en sık nerede?" hayır.
    Kuşkulu soruda False döner: yanıtı LLM yazar.
    item_names verilirse eşya adındaki sözcükler ("Suç ve Ceza"daki "ve") soruyu karmaşık yapmaz."""
    names = list(item_names)
    asked = tokens(question)
    words = _WHERE_PHRASE.sub("nerede", " ".join(_without_item_name(asked, names))).split()
    if not _COMPLEX_WORDS.isdisjoint(words) or any(w.startswith(_COMPLEX_STEMS) for w in words):
        return False
    if asked and len(words) <= (0 if names else 1):  # yalnızca eşyanın adı: "Cüzdanım?"
        return True
    asks_where = sum(w in _WHERE_WORDS for w in words)
    asks_put = "nereye" in words and any(w in _PUT_WORDS for w in words)
    return asks_where + asks_put == 1 and parse_relation(" ".join(words)) is None  # "masanın üstündeki termos nerede"


def _room_label(name: str) -> str:
    return locative(name) or f"({name})"


def _seen(last: Place, include_room: bool, now: datetime | None = None) -> str:
    when = f"en son {local_time(last.seen_at, now=now)} " if last.seen_at else ""
    room = f"{_room_label(last.room_name)} " if include_room and last.room_name else ""
    return f"{when}{room}görüldü: {last.text}"


def format_quick_answer(
    item_name: str, last: Place | None, *, now: datetime | None = None, include_room: bool = False,
) -> str:
    """Son konumdan LLM'siz yanıt. Konum metni olgulardakiyle aynıdır: "kitaplık, alttan 1. raf" gibi parçalı metin
    cümlenin ortasında bozuk duracağı için sona yazılır."""
    if last is None:
        return f"{item_name} için henüz kayıtlı bir konum yok."
    return f"{item_name} {_seen(last, include_room, now)}".rstrip(".") + "."


# --- ters sorgu: "çalışma masasının üstünde ne var?" ---

_CONTENTS = re.compile(r"\bneler\b|\bne (?:var|dur|bulun|görün)|\bhangi eşya")
_KI = re.compile(r"(?<=[dt][ae])ki(?:ler(?:de|i)?)?\b")  # "üstündeki eşyalar", "üstündekiler" -> "üstünde"


@dataclass(frozen=True)
class AnchorQuery:
    """Soruda adı geçen tek çapa ve varsa sorulan ilişki ile raf katı."""
    anchor_id: int
    anchor_name: str
    relation: Relation | None
    shelf_level: int | None
    words: frozenset[int]  # tokens(soru) sırasına göre çapa ve oda adına uyan sözcükler
    room_name: str | None = None


def asks_contents(question: str) -> bool:
    """"... ne var?", "... neler duruyor?" Eşyanın yerini değil, bir yerdeki eşyaları soruyor."""
    return _CONTENTS.search(" ".join(tokens(question))) is not None


def _name_words(words: Sequence[str], name: str) -> frozenset[int]:
    return frozenset(i for i, word in enumerate(words) if name_score([word], name))


def _asked_place(words: Sequence[str], anchor: Anchor) -> tuple[Relation | None, int | None] | None:
    """Sorulan (ilişki, raf katı). Belirtilmeyen None'dır. İlişki başka bir şeye aitse veya raf katı
    çözülemiyorsa None: yanlış yerin listesi verilmesin."""
    text = _KI.sub("", " ".join(words))
    # "IKEA rafında" sorusundaki "rafında" çapanın adıdır, ilişki sayılmaz.
    relation = parse_relation(" ".join(w for w in text.split() if not name_score([w], anchor.name)))
    if relation is not None:
        # "Masanın" sözcüğü "çalışma masası"na da uyar: çapa, adının soruda geçen parçasıyla aranır.
        spoken = " ".join(part for part in tokens(anchor.name) if name_score(words, part))
        placement = parse_placement(text, [(anchor.id, spoken)])
        if placement is None or placement.relation != relation:  # "masadaki kutunun içinde"
            return None
    level = parse_shelf_level(text, anchor.shelf_levels)
    if level is not None:
        return Relation.inside, level
    if any(parse_shelf_level(text, levels) is not None for levels in (None, 1000)):
        return None  # olmayan raf ya da raf sayısı bilinmeyen kitaplığın "en üst rafı"
    return Relation(relation) if relation else None, None


def find_anchor_queries(
    session: Session, question: str, rooms: dict[int, str], named_rooms: dict[int, frozenset[int]],
) -> list[AnchorQuery]:
    """Yalnızca farklı odalardaki adaş çapalar birlikte sorulabilir."""
    if len(named_rooms) > 1:
        return []
    room_words = next(iter(named_rooms.values()), frozenset())
    words = ["" if i in room_words else word for i, word in enumerate(tokens(question))]
    if any(w.startswith(("nere", "nerde")) for w in words) or _WHERE_PHRASE.search(" ".join(words)):
        return []  # "masa nerede", "masanın üstündeki vazo nerede"
    query = select(Anchor).order_by(Anchor.room_id, Anchor.id)
    if named_rooms:
        query = query.where(Anchor.room_id == next(iter(named_rooms)))
    anchors = session.scalars(query).all()
    names = [(a.id, [a.name]) for a in anchors]
    relation_words = {i for i, word in enumerate(words) if parse_relation(word)}
    ids = find_items(question, names, exclude=room_words, longest=True)
    matches = [a for a in anchors if a.id in ids]
    if len({name_key(a.name) for a in matches}) > 1:  # "kitaplığın 2. rafında" ayrıca "raf" sorulmadı
        ids = find_items(question, names, exclude=room_words | relation_words, longest=True)
        matches = [a for a in anchors if a.id in ids]
    if len({name_key(a.name) for a in matches}) != 1 or len({a.room_id for a in matches}) != len(matches):
        return []
    found = _name_words(words, matches[0].name) | room_words
    if find_items(question, names, exclude=found | relation_words):
        return []  # "masanın ve kitaplığın üstünde": adı daha az uyan ikinci bir çapa da geçiyor
    result = []
    for anchor in matches:
        place = _asked_place(words, anchor)
        if place is None:
            return []
        room = rooms[anchor.room_id] if len(rooms) > 1 else None
        result.append(AnchorQuery(anchor.id, anchor.name, *place, found, room))
    return result


def find_anchor_query(session: Session, question: str) -> AnchorQuery | None:
    """Yalnızca tek bir çapa belirlenebildiğinde döndür."""
    rooms = dict(session.execute(select(Room.id, Room.name)).all())
    queries = find_anchor_queries(session, question, rooms, room_mentions(question, rooms.items()))
    return queries[0] if len(queries) == 1 else None


def anchor_contents(
    session: Session, queries: Sequence[AnchorQuery], items: Sequence[Item],
) -> dict[int, list[tuple[Item, Place]]]:
    """En son konumu sorulan yer olan eşyalar. Eskiden orada olup başka yerde görülen eşya listeye girmez."""
    targets = {q.anchor_id: q for q in queries}
    found = {aid: [] for aid in targets}
    latest = latest_by_item(session)
    for item in items:
        if item.id not in latest:
            continue
        last, _ = latest[item.id]
        query = targets.get(last.anchor_id)
        if query and query.relation in (None, last.relation) and query.shelf_level in (None, last.shelf_level):
            found[query.anchor_id].append((item, last))
    return found


_VOWEL_HARMONY = {"a": "ı", "ı": "ı", "e": "i", "i": "i", "o": "u", "u": "u", "ö": "ü", "ü": "ü"}
_SOFTENED = {"k": "ğ", "p": "b", "ç": "c"}
# Sıfatla kullanılınca iyelik eki almış gibi görünen adlar: "büyük kutuda", ama "mutfak dolabında".
_PLAIN_NOUNS = frozenset("halı kapı koli kutu saksı tepsi".split())


def _suffixable(name: str) -> tuple[str, str] | None:
    """Adın küçük harfli son sözcüğü ve son ünlüsü. "TV", "masa 2" gibi okunuşu belirsiz adlarda None."""
    last = name.split()[-1] if name.split() else ""
    if not last.isalpha() or (len(last) > 1 and last.isupper()):
        return None
    word = normalize(last)
    vowels = [c for c in word if c in _VOWEL_HARMONY]
    return (word, vowels[-1]) if vowels else None


def genitive(name: str) -> str:
    """'çalışma masası' -> 'çalışma masasının', 'kitaplık' -> 'kitaplığın'. Ek belirsizse ad olduğu gibi kalır."""
    if (found := _suffixable(name)) is None:
        return name
    word, vowel = found
    suffix = _VOWEL_HARMONY[vowel] + "n"
    if word[-1] in _VOWEL_HARMONY:
        return f"{name}n{suffix}"
    syllables = sum(c in _VOWEL_HARMONY for c in word)
    if syllables > 1 and word[-1] in _SOFTENED and word[-2] in _VOWEL_HARMONY and not word.endswith("top"):
        name = name[:-1] + _SOFTENED[word[-1]]  # tek heceliler ve "laptop" yumuşamaz
    return name + suffix


def locative(name: str) -> str | None:
    """'çalışma masası' -> 'çalışma masasında', 'kitaplık' -> 'kitaplıkta'. Ek belirsizse None."""
    if (found := _suffixable(name)) is None:
        return None
    word, vowel = found
    suffix = "a" if vowel in "aıou" else "e"
    if word[-1] in "fstkçşhp":
        return f"{name}t{suffix}"
    possessive = len(name.split()) > 1 and word[-1] in "ıiuü" and word not in _PLAIN_NOUNS
    return f"{name}{'n' if possessive else ''}d{suffix}"


def _relation_word(relation: Relation, owner: str = "") -> str:
    return RELATION_TR[relation].format(a=owner).strip()


def _capitalize_place(text: str) -> str:
    # "IKEA" ve "iPhone standı" gibi özel yazımları koru.
    if text and text.split()[0].islower():
        return ("İ" if text[0] == "i" else text[0].upper()) + text[1:]
    return text


def place_title(relation: Relation | None, name: str | None, detail: dict | None = None) -> str:
    """Ekran için kısa konum. LLM olguları ve API'nin text alanı describe kullanmaya devam eder."""
    if not relation or not name or _suffixable(name) is None:
        return _capitalize_place(describe(relation, name, detail))
    detail = detail or {}
    level = _shelf_of(detail)
    if relation == Relation.inside and level:
        title = f"{locative(name)} alttan {level}. raf"
    else:
        title = surface_phrase(relation, name) or _relation_word(relation, genitive(name))
        if level:
            title += f", alttan {level}. raf"
    if detail.get("stack_position"):
        title += f", yığında üstten {detail['stack_position']}. sıra"
    for neighbor in detail.get("neighbors") or []:
        title += f", {genitive(neighbor)} yanında"
    return _capitalize_place(title)


def format_contents_answer(
    query: AnchorQuery, contents: Sequence[tuple[str, Relation | None]], *, grouped: bool = False,
) -> str:
    """Ters sorgunun LLM'siz yanıtı. contents: (eşya adı, son konumdaki ilişki)."""
    name = " ".join(query.anchor_name.split())
    if query.shelf_level is not None:
        place = f"{genitive(name)} alttan {query.shelf_level}. rafında"
    elif query.relation is not None:
        place = _relation_word(query.relation, genitive(name))
    else:
        place = locative(name) or f"{name} çevresinde"
    room = _room_label(query.room_name) if query.room_name else ""
    place = _capitalize_place(f"{room} {place}" if room else place)
    listed = []
    for item_name, relation in contents:
        # "Masada" denince üstü anlaşılır. Altındaki veya yanındaki eşyanın yeri ayrıca yazılır.
        beside = query.relation is None and relation not in (None, Relation.on, Relation.inside)
        listed.append(f"{item_name} ({_relation_word(relation)})" if beside else item_name)
    if grouped:
        names = ", ".join(listed) or "kayıtlı bir eşya görünmüyor"
        return f"{_capitalize_place(room)}: {names}".rstrip(".") + "."
    if not contents:
        return f"{place} kayıtlı bir eşya görünmüyor."
    return f"{place} şu eşyalar görünüyor: {', '.join(listed)}".rstrip(".") + "."


def fact_sheet(session: Session, item: Item, last: Place | None, *, include_room: bool | None = None) -> str:
    """LLM'e verilecek olgular için kanıtla aynı son kaydı kullan."""
    if not last:
        return f"- {item.name}: hiç görülmedi."
    if include_room is None:
        include_room = session.scalar(select(Room.id).offset(1).limit(1)) is not None
    lines = [f"- {item.name}: {_seen(last, include_room)}."]
    freq = most_frequent(session, item.id)
    if freq:
        places = []
        for p in freq:
            room = f"{_room_label(p.room_name)} " if include_room and p.room_name else ""
            places.append(f"{room}{p.text} ({p.count} kez)")
        lines.append("  En sık görüldüğü yerler: " + "; ".join(places))
    return "\n".join(lines)

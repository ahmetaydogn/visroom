"""Soru cevaplama: önce veritabanından olguları çıkar, sonra seçilen LLM ile cümleye çevir.

Küçük (3-4B) bir model için tool-calling yerine "önce getir, sonra yaz" yaklaşımı daha güvenilir.
Sağlayıcıya ulaşılamazsa olguların kendisi döner. Tek eşyanın son yerini veya bir çapadaki eşyaları soran basit
sorular LLM'e hiç gitmeden şablonla yanıtlanır (`whereabouts.py`).

`prepare_answer` yalnızca veritabanını okur, `complete_answer` yalnızca GPU'yu veya ağı bekler. API ikisinin arasında
oturumu kapatır: uzun süren bir model çağrısı veritabanı havuzundan bağlantı tutmaz.
"""

import logging
import re
from dataclasses import dataclass

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import cloud_ai
from .config import get_settings
from .gpulock import GpuBusyError, gpu_lock
from .models import Item, Room
from .schemas import reference_image_url
from .textmatch import find_items, room_mentions
from .whereabouts import (
    Place, anchor_contents, asks_contents, fact_sheet, find_anchor_queries, format_contents_answer, format_quick_answer,
    is_simple_location_question, last_seen,
)

log = logging.getLogger("visroom.llm")

LLM_TIMEOUT = 120  # sn
GPU_WAIT_TIMEOUT = 10.0  # sn: worker GPU'dayken kullanıcı daha fazla beklemez, olgulardan hazır yanıt alır

SYSTEM = (
    "Sen Visroom'sun, kullanıcının odasındaki eşyaların yerini bilen bir asistansın. "
    "Sadece verilen olgulara dayanarak kısa ve doğal Türkçe cevap ver. "
    "Olgularda olmayan bir yer uydurma. Eşya hiç görülmediyse bunu söyle. "
    "Kullanıcıya 'sen' diye hitap et: 'Termosun masanın üstünde.' Bir iki cümleyi geçme."
)

_CLOSED_THINKING = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_THINK_END = re.compile(r"</think>", re.IGNORECASE)
_THINK_START = re.compile(r"<think>", re.IGNORECASE)


def strip_thinking(text: str) -> str:
    """Düşünen modellerin (ör. Qwen3 Thinking) akıl yürütmesini at, yalnızca cevabı bırak.
    Bazı şablonlar açılış etiketini göndermez: son `</think>` öncesi de düşüncedir. Token sınırında kesilen yanıtta
    kapanış etiketi hiç gelmez: `<think>` sonrası tamamen silinir."""
    text = _CLOSED_THINKING.sub("", text)
    text = _THINK_END.split(text)[-1]
    return _THINK_START.split(text, maxsplit=1)[0].strip()


@dataclass(frozen=True)
class PreparedAnswer:
    """Veritabanından okunmuş, oturum kapandıktan sonra da kullanılabilen saf veri."""
    items: list[int]
    facts: str
    evidences: list[dict]
    fallback: str  # LLM'e ulaşılamazsa verilecek olgu metni
    template: str | None = None  # doluysa LLM hiç çağrılmaz, bu hazır yanıt verilir
    llm_optional: bool = False  # hazır yanıt istenirse LLM'e yeniden yazdırılabilir (AskOut.quick)


def _with_places(places: list[tuple[Item, Place | None]], facts: list[str], **template) -> PreparedAnswer:
    """Eşyaların olgularını ve son konum kanıtlarını tek yanıtta topla."""
    evidences = [
        # Görseller ve adresleri yalnızca istemciye gider.
        {
            "item_id": item.id, "item_name": item.name, "sighting_id": last.sighting_id,
            "title": last.title,
            "text": last.text, "room_name": last.room_name, "seen_at": last.seen_at, "evidence_url": last.evidence_url,
            "reference_urls": [reference_image_url(item.id, rid) for rid in sorted(r.id for r in item.references)],
        }
        for item, last in places if last is not None
    ]
    # Kullanıcıya madde işaretsiz göster.
    fallback = "\n".join(sheet.removeprefix("- ") for sheet in facts)
    return PreparedAnswer([item.id for item, _ in places], "\n".join(facts), evidences, fallback, **template)


def _prepare_contents(
    session: Session, question: str, items: list[Item], catalog: list[tuple[int, list[str]]],
    rooms: dict[int, str], named_rooms: dict[int, frozenset[int]],
) -> PreparedAnswer | None:
    """Adaş çapaları oda sırasıyla yanıtla. Kanıtlar da aynı sırada olsun."""
    queries = find_anchor_queries(session, question, rooms, named_rooms)
    if not queries or find_items(question, catalog, exclude=queries[0].words):
        return None
    contents = anchor_contents(session, queries, items)
    lines, places = [], []
    for query in queries:
        rows = contents[query.anchor_id]
        places.extend(rows)
        lines.append(format_contents_answer(
            query, [(item.name, last.relation) for item, last in rows], grouped=len(queries) > 1,
        ))
    facts = [fact_sheet(session, item, last, include_room=len(rooms) > 1) for item, last in places]
    return _with_places(places, facts, template=" ".join(lines))


def prepare_answer(session: Session, question: str, *, allow_quick: bool = False) -> PreparedAnswer:
    """Sorudaki eşyaların olgularını, kanıtlarını ve LLM'siz yedek yanıtını veritabanından topla.
    allow_quick: tek eşyanın son konumunu soran basit soruda LLM yerine şablon yanıt hazırlanır.
    Bir çapadaki eşyaları soran ters sorgu her zaman şablonla yanıtlanır."""
    items = session.scalars(select(Item).order_by(Item.id)).all()
    catalog = [(i.id, [i.name, *(i.aliases or [])]) for i in items]
    rooms = {r.id: r.name for r in session.scalars(select(Room)).all()}
    named_rooms = room_mentions(question, rooms.items(), (n for _, names in catalog for n in names))
    ids = find_items(question, catalog, exclude=frozenset().union(*named_rooms.values()))
    # "Masanın üstünde ne var?" sorusundaki "masanın" kayıtlı "masa lambası"na da uyar, yine de çapa sorulmuştur.
    if not ids or asks_contents(question):
        contents = _prepare_contents(session, question, items, catalog, rooms, named_rooms)
        if contents is not None:
            return contents
    if not ids:
        return PreparedAnswer([], "", [], "Bu soruda kayıtlı bir eşya bulamadım.")

    by_id = {i.id: i for i in items}
    places = [(by_id[item_id], last_seen(session, item_id)) for item_id in ids]
    multiple = len(rooms) > 1
    facts = [fact_sheet(session, item, last, include_room=multiple) for item, last in places]
    if allow_quick and len(places) == 1:
        item, last = places[0]
        if is_simple_location_question(question, [item.name, *(item.aliases or [])]):
            text = format_quick_answer(item.name, last, include_room=multiple)
            return _with_places(places, facts, template=text, llm_optional=True)
    return _with_places(places, facts)


def _generate(messages: list[dict]) -> str:
    s = get_settings()
    if s.llm_provider == "openai_compat":
        return cloud_ai.chat_completion(
            messages, model=s.cloud_llm_model, max_tokens=256, timeout=LLM_TIMEOUT, settings=s,
        )
    # Worker fotoğraf işlerken yerel LLM yüklenip 8 GB'ı aşmasın: kilit alınamazsa GpuBusyError.
    # keep_alive gönderilmez, OLLAMA_KEEP_ALIVE=2m geçerli kalır.
    # trust_env=False: ortamdaki HTTP_PROXY soruyu ve olguları dışarı yönlendirmesin.
    with gpu_lock(required=True, wait_timeout=GPU_WAIT_TIMEOUT):
        with httpx.Client(trust_env=False, timeout=LLM_TIMEOUT) as client:
            r = client.post(
                f"{s.ollama_url}/api/chat",
                json={"model": s.llm_model, "stream": False, "think": False, "messages": messages},
            )
    r.raise_for_status()
    return r.json()["message"]["content"]


def complete_answer(question: str, prepared: PreparedAnswer) -> dict:
    """Hazırlanan olguları seçilen LLM'e cümleye çevirt. Veritabanına dokunmaz.
    Hazır yanıt varsa GPU kilidi alınmaz ve hiçbir sağlayıcıya istek gitmez."""
    if prepared.template is not None:
        return {
            "answer": prepared.template, "items": prepared.items, "facts": prepared.facts,
            "evidences": prepared.evidences, "quick": prepared.llm_optional,
        }
    text = prepared.fallback
    if prepared.items:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Olgular:\n{prepared.facts}\n\nSoru: {question}"},
        ]
        try:
            text = strip_thinking(_generate(messages))
            if not text:
                log.warning("LLM yalnızca düşünce metni veya boş yanıt döndürdü; yanıt olgulardan hazırlandı")
                text = prepared.fallback
        except GpuBusyError:
            log.warning("GPU meşgul; LLM çağrılmadı, yanıt olgulardan hazırlandı")
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as e:
            text = f"(LLM'e ulaşılamadı: {e.__class__.__name__}) {prepared.facts}"
    return {"answer": text, "items": prepared.items, "facts": prepared.facts, "evidences": prepared.evidences}


def answer(session: Session, question: str) -> dict:
    """Tek adımda yanıtla. Uzun yaşayan API oturumları için iki aşamayı ayrı ayrı kullan."""
    return complete_answer(question, prepare_answer(session, question))

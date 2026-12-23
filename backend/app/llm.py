"""Soru cevaplama: önce veritabanından olguları çıkar, sonra seçilen LLM ile cümleye çevir.

Küçük (3-4B) bir model için tool-calling yerine "önce getir, sonra yaz" yaklaşımı daha güvenilir.
Sağlayıcıya ulaşılamazsa olguların kendisi döner.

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
from .models import Item
from .schemas import reference_image_url
from .textmatch import find_items
from .whereabouts import fact_sheet, last_seen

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
    fallback: str  # LLM'siz verilecek hazır yanıt


def prepare_answer(session: Session, question: str) -> PreparedAnswer:
    """Sorudaki eşyaların olgularını, kanıtlarını ve LLM'siz hazır yanıtını veritabanından topla."""
    items = session.scalars(select(Item)).all()
    ids = find_items(question, [(i.id, [i.name, *(i.aliases or [])]) for i in items])
    if not ids:
        return PreparedAnswer([], "", [], "Bu soruda kayıtlı bir eşya bulamadım.")

    by_id = {i.id: i for i in items}
    sheets, evidences = [], []
    for item_id in ids:
        item = by_id[item_id]
        last = last_seen(session, item_id)
        sheets.append(fact_sheet(session, item, last))
        if last is None:
            continue
        # Görseller ve adresleri yalnızca istemciye gider.
        evidences.append({
            "item_id": item.id, "item_name": item.name, "sighting_id": last.sighting_id,
            "text": last.text, "seen_at": last.seen_at, "evidence_url": last.evidence_url,
            "reference_urls": [reference_image_url(item.id, rid) for rid in sorted(r.id for r in item.references)],
        })
    # Kullanıcıya madde işaretsiz göster.
    fallback = "\n".join(sheet.removeprefix("- ") for sheet in sheets)
    return PreparedAnswer(ids, "\n".join(sheets), evidences, fallback)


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
    """Hazırlanan olguları seçilen LLM'e cümleye çevirt. Veritabanına dokunmaz."""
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

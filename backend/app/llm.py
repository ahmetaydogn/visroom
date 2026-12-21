"""Soru cevaplama: önce veritabanından olguları çıkar, sonra seçilen LLM ile cümleye çevir.

Küçük (3-4B) bir model için tool-calling yerine "önce getir, sonra yaz" yaklaşımı daha güvenilir.
Sağlayıcıya ulaşılamazsa olguların kendisi döner.
"""

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from . import cloud_ai
from .config import get_settings
from .gpulock import gpu_lock
from .models import Item
from .schemas import reference_image_url
from .textmatch import find_items
from .whereabouts import fact_sheet, last_seen

SYSTEM = (
    "Sen Visroom'sun, kullanıcının odasındaki eşyaların yerini bilen bir asistansın. "
    "Sadece verilen olgulara dayanarak kısa ve doğal Türkçe cevap ver. "
    "Olgularda olmayan bir yer uydurma. Eşya hiç görülmediyse bunu söyle. "
    "Kullanıcıya 'sen' diye hitap et: 'Termosun masanın üstünde.' Bir iki cümleyi geçme."
)


def strip_thinking(text: str) -> str:
    """Düşünen modeller (ör. Qwen3 Thinking) cevabın önüne akıl yürütme ekler; sadece son kısmı al."""
    return text.rsplit("</think>", 1)[-1].strip()


def answer(session: Session, question: str) -> dict:
    items = session.scalars(select(Item)).all()
    ids = find_items(question, [(i.id, [i.name, *(i.aliases or [])]) for i in items])
    if not ids:
        return {"answer": "Bu soruda kayıtlı bir eşya bulamadım.", "items": [], "facts": "", "evidences": []}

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
    facts = "\n".join(sheets)
    s = get_settings()
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Olgular:\n{facts}\n\nSoru: {question}"},
    ]
    try:
        if s.llm_provider == "openai_compat":
            content = cloud_ai.chat_completion(
                messages, model=s.cloud_llm_model, max_tokens=256, timeout=120, settings=s,
            )
        else:
            # Worker fotoğraf işlerken yerel LLM yüklenip 8 GB'ı aşmasın.
            # keep_alive gönderilmez, OLLAMA_KEEP_ALIVE=2m geçerli kalır.
            with gpu_lock():
                r = httpx.post(
                    f"{s.ollama_url}/api/chat",
                    json={"model": s.llm_model, "stream": False, "think": False, "messages": messages},
                    timeout=120,
                )
            r.raise_for_status()
            content = r.json()["message"]["content"]
        text = strip_thinking(content)
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as e:
        text = f"(LLM'e ulaşılamadı: {e.__class__.__name__}) {facts}"
    return {"answer": text, "items": ids, "facts": facts, "evidences": evidences}

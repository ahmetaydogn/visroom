"""Soru cevaplama: önce veritabanından olguları çıkar, sonra yerel LLM (Ollama) ile cümleye çevir.

Küçük (3-4B) bir model için tool-calling yerine "önce getir, sonra yaz" yaklaşımı daha güvenilir.
Ollama çalışmıyorsa olguların kendisi döner.
"""

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import get_settings
from .gpulock import gpu_lock
from .models import Item
from .textmatch import find_items
from .whereabouts import fact_sheet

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
        return {"answer": "Bu soruda kayıtlı bir eşya bulamadım.", "items": [], "facts": ""}

    by_id = {i.id: i for i in items}
    facts = "\n".join(fact_sheet(session, by_id[i]) for i in ids)
    s = get_settings()
    try:
        # GPU kilidi: worker fotoğraf işlerken LLM yüklenip 8 GB'ı aşmasın. keep_alive gönderilmez:
        # OLLAMA_KEEP_ALIVE=2m geçerli kalır, art arda sorular hızlı olur (worker gerekirse kendisi boşaltır).
        with gpu_lock():
            r = httpx.post(
                f"{s.ollama_url}/api/chat",
                json={
                    "model": s.llm_model,
                    "stream": False,
                    "think": False,
                    "messages": [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"Olgular:\n{facts}\n\nSoru: {question}"},
                    ],
                },
                timeout=120,
            )
        r.raise_for_status()
        text = strip_thinking(r.json()["message"]["content"])
    except (httpx.HTTPError, KeyError, ValueError) as e:  # ValueError: bozuk JSON
        text = f"(LLM'e ulaşılamadı: {e.__class__.__name__}) {facts}"
    return {"answer": text, "items": ids, "facts": facts}

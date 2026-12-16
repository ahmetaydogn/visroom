"""Yerel görsel dil modeli (Ollama, ör. Qwen3-VL) ile 'bu eşya masanın üstünde mi?' sorusu.

Sadece geometri belirsiz kaldığında çağrılır (spatial.vlm_candidate). Fotoğraf hiçbir buluta gitmez:
Ollama aynı makinede, kendi konteynerinde çalışır.
"""

from __future__ import annotations

import base64
import io

import httpx
from PIL import Image, ImageDraw

from ..config import get_settings
from ..llm import strip_thinking
from ..spatial import Box

MAX_SIDE = 1024  # küçük modeller için yeterli; daha büyüğü yavaşlatır


def mark(image: Image.Image, box: Box) -> Image.Image:
    """Eşyanın etrafına kırmızı kutu çiz, uzun kenarı MAX_SIDE olacak şekilde küçült."""
    img = image.copy()
    d = ImageDraw.Draw(img)
    width = max(3, round(max(img.size) / 250))
    pad = width * 2
    # Görüntü sınırına kırp: kenardaki eşyanın kutusu dışarı taşıp kaybolmasın.
    w, h = img.size
    x1, x2 = (min(max(v, 0), w - 1) for v in (box.x1 - pad, box.x2 + pad))
    y1, y2 = (min(max(v, 0), h - 1) for v in (box.y1 - pad, box.y2 + pad))
    d.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=width)
    scale = MAX_SIDE / max(img.size)
    if scale < 1:
        img = img.resize((round(img.width * scale), round(img.height * scale)))
    return img


def question(item: str, anchor: str) -> str:
    # İngilizce: küçük VLM'ler evet/hayır sorularında İngilizcede daha tutarlı. Kullanıcıya görünmez.
    return (
        f"Look at the object inside the red box (it is a {item}). "
        f"Is it resting on the {anchor}, either directly on its surface or on top of other things "
        f"that are on the {anchor}? Answer with exactly one word: yes or no."
    )


def parse_answer(text: str) -> bool | None:
    """'Yes.' -> True, 'no' -> False, başka bir şey -> None (emin değiliz: kaydetme).
    Düşünen model gelirse '<think>...</think>' kısmı atılır."""
    words = strip_thinking(text).lower().split()
    if not words:
        return None
    first = words[0].strip(".,!:;\"'")
    if first in ("yes", "evet"):
        return True
    if first in ("no", "hayır", "hayir"):
        return False
    return None


def ask_on(image: Image.Image, box: Box, item: str, anchor: str, retries: int = 1) -> bool | None:
    """VLM'e sor. Ulaşılamazsa ya da cevap anlaşılmazsa None.
    Bir kez yeniden dener: model diskten soğuk yüklenirken ilk cevap boş dönebiliyor (ölçüm: 164 sn, None)."""
    for _ in range(retries + 1):
        answer = _ask_once(image, box, item, anchor)
        if answer is not None:
            return answer
    return None


def _ask_once(image: Image.Image, box: Box, item: str, anchor: str) -> bool | None:
    s = get_settings()
    buf = io.BytesIO()
    mark(image, box).save(buf, format="JPEG", quality=90)
    try:
        r = httpx.post(
            f"{s.ollama_url}/api/chat",
            json={
                "model": s.vlm_model,
                "stream": False,
                "think": False,
                "options": {"temperature": 0, "num_predict": 5},
                "messages": [{
                    "role": "user",
                    "content": question(item, anchor),
                    "images": [base64.b64encode(buf.getvalue()).decode()],
                }],
            },
            timeout=180,
        )
        r.raise_for_status()
        return parse_answer(r.json()["message"]["content"])
    except (httpx.HTTPError, KeyError, ValueError):  # ValueError: bozuk JSON
        return None

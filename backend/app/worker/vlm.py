"""Yerel Ollama ile konum doğrulama ve kapalı katalogdan kitap sırtı okuma."""

from __future__ import annotations

import base64
import io
import json
import logging
import math

import httpx
from PIL import Image, ImageDraw

from ..config import get_settings
from ..llm import strip_thinking
from ..spatial import Box
from .vision import resize_for_inference

MAX_SIDE = 1024  # küçük modeller için yeterli; daha büyüğü yavaşlatır
log = logging.getLogger(__name__)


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


def _encode(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def _chat(encoded: str, prompt: str, num_predict: int) -> str | None:
    s = get_settings()
    try:
        r = httpx.post(
            f"{s.ollama_url}/api/chat",
            json={
                "model": s.vlm_model,
                "stream": False,
                "think": False,
                "options": {"temperature": 0, "num_predict": num_predict},
                "messages": [{
                    "role": "user",
                    "content": prompt,
                    "images": [encoded],
                }],
            },
            timeout=180,
        )
        r.raise_for_status()
        content = r.json()["message"]["content"]
        return content if isinstance(content, str) else None
    except (httpx.HTTPError, KeyError, TypeError, ValueError):
        return None


def _ask_once(image: Image.Image, box: Box, item: str, anchor: str) -> bool | None:
    text = _chat(_encode(mark(image, box)), question(item, anchor), 5)
    return parse_answer(text) if text else None


def crop_region(image: Image.Image, box: Box, pad_frac: float = 0.08, max_side: int = MAX_SIDE) -> Image.Image:
    """İnce yazıları korumak için önce orijinal fotoğraftan kırp, sonra küçült."""
    dx, dy = box.w * pad_frac, box.h * pad_frac
    left, top = max(0, math.floor(box.x1 - dx)), max(0, math.floor(box.y1 - dy))
    right = min(image.width, math.ceil(box.x2 + dx))
    bottom = min(image.height, math.ceil(box.y2 + dy))
    if left >= right or top >= bottom:
        raise ValueError("Kitap bölgesi görüntünün dışında veya boş")
    return resize_for_inference(image.crop((left, top, right, bottom)), max_side)[0]


def spine_question(catalog: list[str], orientation: str = "stack") -> str:
    order = "TOP to BOTTOM" if orientation == "stack" else "TOP to BOTTOM (or LEFT to RIGHT if vertical)"
    # Qwen3-VL 4B, JSON dizisi biçiminde verilen kataloğu yanıta kopyalayabiliyor.
    items = "\n".join(f"- {title}" for title in catalog)
    return (
        "Look carefully at the book spines in this image.\n"
        "Here is the user's known book list:\n"
        f"{items}\n\n"
        "Which of these books are clearly readable on the book spines in this image? "
        f"Return ONLY a JSON array of the matching titles from the list above, ordered from {order}. "
        "Do NOT guess or include any book whose title you cannot actually read. "
        "If none are readable, return []."
    )


def _parse_spines(text: str) -> list[str] | None:
    """None bozuk yanıttır, [] ise geçerli bir negatif sonuçtur."""
    if not isinstance(text, str):
        return None
    text = strip_thinking(text)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or end < start or "{" in text[:start] or "<think>" in text:
        return None
    try:
        titles = json.loads(text[start:end + 1])
    except ValueError:
        return None
    if not all(isinstance(title, str) for title in titles):
        return None
    return [title.strip() for title in titles if title.strip()]


def parse_spine_list(text: str) -> list[str]:
    return _parse_spines(text) or []


def read_book_spines(
    image: Image.Image, box: Box, catalog: list[str], *, orientation: str = "stack",
    pad_frac: float = 0.08, retries: int = 1,
) -> list[str]:
    """Yalnızca Vision boşaltıldıktan sonra çağrılır. Tam fotoğrafı asla yedek olarak gönderme."""
    if not catalog:
        return []
    try:
        encoded = _encode(crop_region(image, box, pad_frac))
    except ValueError:
        return []
    prompt = spine_question(catalog, orientation)
    for _ in range(retries + 1):
        text = _chat(encoded, prompt, 256)
        titles = _parse_spines(text) if text else None
        if titles is not None:
            return titles
    log.warning("Kitap sırtı okumasında Ollama'dan geçerli yanıt alınamadı")
    return []

"""Seçilen görsel modelle konum doğrulama, eksik eşya tarama ve katalogsuz kitap sırtı okuma."""

from __future__ import annotations

import base64
import io
import json
import logging
import math
import time
import unicodedata
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from dataclasses import dataclass, field
from datetime import datetime
from queue import Empty, SimpleQueue
from threading import Event, Lock
from typing import TypeVar

import httpx
import numpy as np
from PIL import Image, ImageDraw

from .. import cloud_ai
from ..book_candidates import SpineLine, book_prompt, parse_book_candidates
from ..config import Settings, get_settings
from ..llm import strip_thinking
from ..spatial import Box
from ..textmatch import normalize
from .vision import JobTimeoutException, resize_for_inference

MAX_SIDE = 1024  # küçük modeller için yeterli; daha büyüğü yavaşlatır
WIDE_STRIP_RATIO = 2.5  # daha geniş raf şeridi MAX_SIDE'a küçülünce sırt yazıları okunmaz olur
STRIP_OVERLAP = 0.18    # komşu parçaların ortak payı: kesim yerindeki sırt en az bir parçada bütün kalsın
VLM_TIMEOUT = 180.0     # sn: tek isteğin üst sınırı (soğuk model yüklemesi ~164 sn ölçüldü)
ITEM_VLM_TIMEOUT = 30.0
ITEM_FAILURE_LIMIT = 2
# Eşya modeli görseli 32 px'lik karelerle sayar. Kısa kenar 1024 iken fotoğraf 2519 yerine 1401 token tuttu ve doğruluk
# düşmedi (kendi eşyalar 70/70). 768'de termos 5 turun 2'sinde kaçtı.
ITEM_PHOTO_SHORT_SIDE = 1024
ITEM_PHOTO_STEP = 32
# Yerel `qwen3-vl:8b-instruct` 8 GB ekran kartında bu bağlamla çalışır. Ollama her görseli en az yaklaşık 1000 token
# sayar: oda fotoğrafı (en çok 4096) ve üç referans sığar, dördüncüsü kare fotoğrafta taşar.
LOCAL_CONTEXT = 8192
LOCAL_REFERENCES = 3
SURFACES = ("floor", "wallshelf")
SURFACE_ANSWERS = (*SURFACES, "furniture", "hanging", "unsure")
REQUEST_ERRORS = (httpx.HTTPError, OSError, KeyError, TypeError, ValueError, RecursionError)
log = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass
class _Budget:
    seconds: float
    deadline: float
    warned: bool = False
    item_failures: int = 0
    lock: Lock = field(default_factory=Lock)
    cancelled: Event = field(default_factory=Event)


_budget: ContextVar[_Budget | None] = ContextVar("vlm_budget", default=None)


@contextmanager
def vlm_budget(seconds: float) -> Iterator[None]:
    """Blok içindeki bütün VLM istekleri tek bir süreyi paylaşır. Blok dışında (ölçüm araçları) bütçe yoktur."""
    token = _budget.set(_Budget(seconds, time.monotonic() + seconds))
    try:
        yield
    finally:
        _budget.reset(token)


def vlm_budget_exhausted() -> bool:
    """Ortak süre doldu mu? Uyarı her gözlemde bir kez yazılır."""
    budget = _budget.get()
    if budget is None:
        return False
    if budget.cancelled.is_set():
        return True
    if time.monotonic() < budget.deadline:
        return False
    with budget.lock:
        if not budget.warned:
            budget.warned = True
            log.warning("VLM süre bütçesi (%g sn) doldu, kalan VLM çağrıları atlanıyor", budget.seconds)
    return True


class VlmPool:
    """Yanıtları çağıranın istediği sırada ver, herhangi bir işin süre aşımını hemen ilet."""

    def __init__(self, workers: int):
        self.executor = ThreadPoolExecutor(max_workers=workers)
        self.finished: SimpleQueue[Future] = SimpleQueue()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is not None and (budget := _budget.get()) is not None:
            budget.cancelled.set()
        self.executor.shutdown(wait=False, cancel_futures=True)

    def submit(self, fn: Callable[..., T], *args) -> Future[T | None]:
        def run():
            if vlm_budget_exhausted():
                return None
            try:
                return fn(*args)
            except JobTimeoutException:
                if (budget := _budget.get()) is not None:
                    budget.cancelled.set()
                raise

        # Her iş ayrı bağlamda, aynı bütçe ve hata sayacıyla çalışır.
        future = self.executor.submit(copy_context().run, run)
        future.add_done_callback(self.finished.put)
        return future

    def result(self, future: Future[T]) -> T | None:
        budget = _budget.get()
        while not future.done():
            remaining = None if budget is None else max(0.0, budget.deadline - time.monotonic())
            try:
                done = self.finished.get(timeout=remaining)
            except Empty:
                vlm_budget_exhausted()
                return None
            if isinstance(done.exception(), JobTimeoutException):
                done.result()
        return future.result()


def _request_timeout(*, item: bool = False) -> float:
    """Tek istek kalan bütçeyi aşmasın."""
    limit = ITEM_VLM_TIMEOUT if item else VLM_TIMEOUT
    budget = _budget.get()
    return limit if budget is None else min(limit, max(0.0, budget.deadline - time.monotonic()))


def _item_disabled() -> bool:
    budget = _budget.get()
    if budget is None:
        return False
    with budget.lock:
        return budget.item_failures >= ITEM_FAILURE_LIMIT


def _item_settings(s: Settings) -> Settings | None:
    """Bağlantının üç alanını birlikte değiştir. Önbellekteki ana ayarlar olduğu gibi kalsın."""
    if not s.item_vlm_enabled or _item_disabled():
        return None
    return s.model_copy(update={
        "cloud_api_base_url": s.item_vlm_base_url,
        "cloud_api_key": s.openrouter_api_key,
        "cloud_vlm_model": s.item_vlm_model.strip(),
    })


def _record_item_result(success: bool) -> None:
    """Ana modelin yanıtı eşya modelinin hata sayacını değiştirmez."""
    budget = _budget.get()
    if budget is None:
        return
    with budget.lock:
        # Daha önce başlamış bir isteğin geç gelen başarısı modeli yeniden açamaz.
        if budget.item_failures >= ITEM_FAILURE_LIMIT:
            return
        budget.item_failures = 0 if success else budget.item_failures + 1
        if budget.item_failures == ITEM_FAILURE_LIMIT:
            log.warning("Eşya modeli art arda iki kez başarısız oldu, bu işte ana modelle devam ediliyor")


def _ask_item(ask: Callable[[Settings | None], T | None], retries: int, *, retry_main: bool = True) -> T | None:
    """İlk denemeyi varsa eşya modeline ayır. Yalnızca None başarısızlıktır."""
    item_settings = _item_settings(get_settings())
    if item_settings is not None:
        retries = min(retries, 1)
    elif not retry_main:
        retries = 0
    for _ in range(retries + 1):
        if vlm_budget_exhausted():
            break
        result = ask(item_settings)
        if item_settings is not None:
            _record_item_result(result is not None)
            item_settings = None
        if result is not None:
            return result
    return None


def item_photo(image: Image.Image) -> Image.Image:
    """Eşya modeline giden oda fotoğrafını küçült, iki kenarı da 32'nin katına yuvarla. Küçük fotoğrafı büyütme.
    Kutular 0-1000 aralığında oransal döndüğü için yuvarlama konumu değiştirmez."""
    image = resize_for_inference(image, 2048)[0]
    if min(image.size) <= ITEM_PHOTO_SHORT_SIDE:
        return image
    scale = ITEM_PHOTO_SHORT_SIDE / min(image.size)
    width, height = (round(side * scale / ITEM_PHOTO_STEP) * ITEM_PHOTO_STEP for side in image.size)
    return image.resize((width, height), Image.Resampling.LANCZOS)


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
    Düşünen model gelirse '<think>...</think>' kısmı, sözcüğün başındaki ve sonundaki markdown süsleri atılır."""
    words = (word.strip(".,!:;\"'*`_") for word in strip_thinking(text).lower().split())
    first = next((word for word in words if word), None)
    if first in ("yes", "evet"):
        return True
    if first in ("no", "hayır", "hayir"):
        return False
    return None


def ask_on(image: Image.Image, box: Box, item: str, anchor: str, retries: int = 1) -> bool | None:
    """VLM'e sor. Ulaşılamazsa ya da cevap anlaşılmazsa None.
    Bir kez yeniden dener: model diskten soğuk yüklenirken ilk cevap boş dönebiliyor (ölçüm: 164 sn, None)."""
    return _ask_item(lambda settings: _ask_once(image, box, item, anchor, settings), retries)


def _encode(image: Image.Image) -> str:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def _ollama_chat(s: Settings, messages: list[dict], options: dict[str, int | float], timeout: float) -> dict:
    """Yerel görsel modele sor, Ollama yanıtının tamamını döndür."""
    if s.reference_search_active or s.twin_anchors_active:
        # Taramadaki bütün istekler aynı bağlamı ister. Değişirse Ollama modeli baştan yükler.
        options = {**options, "num_ctx": LOCAL_CONTEXT}
    # trust_env=False: ortamdaki HTTP_PROXY fotoğrafı dışarı yönlendirmesin.
    with httpx.Client(trust_env=False, timeout=timeout) as client:
        r = client.post(
            f"{s.ollama_url}/api/chat",
            json={"model": s.vlm_model, "stream": False, "think": False, "options": options, "messages": messages},
        )
    r.raise_for_status()
    return r.json()


def ask_parts(
    s: Settings, content: list[dict], *, max_tokens: int, timeout: float, usage: cloud_ai.TokenUsage | None = None,
) -> str:
    """Birden çok görselli soruyu parçaların sırasını koruyarak sor. Ollama bir mesajın görsellerini metnin arasına
    koyamaz, bu yüzden her parça ayrı mesajdır (208 soruluk yerel ölçüm de böyle yapıldı)."""
    if s.vlm_provider == "openai_compat":
        return cloud_ai.chat_completion(
            [{"role": "user", "content": content}], model=s.cloud_vlm_model, temperature=0, max_tokens=max_tokens,
            timeout=timeout, settings=s, usage=usage,
        )
    messages = [
        {"role": "user", "content": part["text"]} if part["type"] == "text" else
        {"role": "user", "content": "", "images": [part["image_url"]["url"].split(",", 1)[1]]}
        for part in content
    ]
    data = _ollama_chat(s, messages, {"temperature": 0, "num_predict": max_tokens}, timeout)
    if usage is not None:
        usage.add({"prompt_tokens": data.get("prompt_eval_count"), "completion_tokens": data.get("eval_count")})
    text = data["message"]["content"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Yerel model boş yanıt verdi")
    return text


def _chat(
    encoded: str, prompt: str, num_predict: int, *, repeat_penalty: float | None = None,
    usage: cloud_ai.TokenUsage | None = None, item_settings: Settings | None = None,
    cloud_max_tokens: int | None = None,
) -> str | None:
    if vlm_budget_exhausted() or (timeout := _request_timeout(item=item_settings is not None)) <= 0:
        return None
    s = item_settings or get_settings()
    try:
        if s.vlm_provider == "openai_compat":
            if item_settings is not None and _item_disabled():
                return None
            messages = [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{encoded}"}},
                ],
            }]
            # Kısa yanıtta akıl yürütme, OCR'de uzun başlık listesi için pay bırak.
            return cloud_ai.chat_completion(
                messages, model=s.cloud_vlm_model,
                max_tokens=cloud_max_tokens or (64 if num_predict <= 16 else max(num_predict, 1024)),
                temperature=0, timeout=timeout, settings=s, usage=usage,
            )

        options: dict[str, int | float] = {"temperature": 0, "num_predict": num_predict}
        if repeat_penalty is not None:
            options["repeat_penalty"] = repeat_penalty
        messages = [{"role": "user", "content": prompt, "images": [encoded]}]
        content = _ollama_chat(s, messages, options, timeout)["message"]["content"]
        return content if isinstance(content, str) else None
    except JobTimeoutException:
        raise
    except REQUEST_ERRORS as exc:
        if item_settings is not None:
            return None  # Ortak sayaç eşik aşılınca tek uyarı yazar.
        error = type(exc).__name__
        if isinstance(exc, httpx.HTTPStatusError):
            error = f"{error}, HTTP {exc.response.status_code}"
        log.warning("VLM isteği başarısız oldu (%s)", error)
        return None


def _ask_once(
    image: Image.Image, box: Box, item: str, anchor: str, item_settings: Settings | None = None,
) -> bool | None:
    text = _chat(_encode(mark(image, box)), question(item, anchor), 5, item_settings=item_settings)
    return parse_answer(text) if text else None


def surface_question(item: str) -> str:
    """Ölçülmüş metin. `question(item, "floor")` kullanma: "yerdeki şeylerin üstünde" sözü masadaki eşyaya da evet dedirtti."""
    return (
        f"Look at the object inside the red box (it is a {item}). What is it resting on? "
        "Answer with exactly one word from this list: floor (directly on the floor or on a rug), "
        "wallshelf (a shelf mounted on the wall that does not reach the floor), "
        "furniture (on or inside a desk, table, bed, chair, sofa, cabinet, bookcase, stand or windowsill), "
        "hanging (hung on a wall, hook, ceiling or another object), unsure."
    )


def parse_surface(text: str) -> str | None:
    """İlk sözcük listedeki cevaplardan biri değilse None."""
    words = (word.strip(".,!:;\"'*`_()") for word in strip_thinking(text).lower().split())
    first = next((word for word in words if word), None)
    return first if first in SURFACE_ANSWERS else None


def ask_surface(image: Image.Image, box: Box, item: str) -> str | None:
    """Eşya yerde mi, duvar rafında mı? "floor" ve "wallshelf" yalnızca güvenilir olduğunda döner.
    Ayrı eşya modeli varsa iki model aynı şeyi söylemeli. Önce ucuz olan eşya modeline sor, ana modele yalnızca bu iki
    cevapta git: sıra kararı değiştirmez, ücreti düşürür. Tek model varsa yalnızca "floor" kabul edilir: 237 eşyada
    ana modelin ve yerel modelin "floor" cevabı 161'de en çok 1, "wallshelf" cevabı 208'de 5-15 kez yanlıştı."""
    if vlm_budget_exhausted():
        return None
    encoded, prompt = _encode(mark(image, box)), surface_question(item)

    def ask(item_settings: Settings | None = None) -> str | None:
        text = _chat(encoded, prompt, 8, item_settings=item_settings)
        return parse_surface(text) if text else None

    s = get_settings()
    first = None
    if s.item_vlm_enabled:
        item_settings = _item_settings(s)
        if item_settings is None:
            return None  # ikinci görüş alınamıyor: yanlış yer yazmaktansa boş bırak
        first = ask(item_settings)
        _record_item_result(first is not None)
        if first not in SURFACES:
            return None if first == "unsure" else first
        if vlm_budget_exhausted():
            return None
    answer = ask() or ask()
    if first is not None:
        return answer if answer == first else None
    return None if answer in ("wallshelf", "unsure") else answer


def _json_object(text: str) -> dict:
    """Modeller JSON'u kod bloğuna sarabiliyor veya önüne bir cümle yazabiliyor. Liste geçerli yanıt değildir."""
    text = strip_thinking(text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or "[" in text[:start]:
        raise ValueError("Yanıtta JSON nesnesi yok")
    data = json.loads(text[start:end + 1])
    if not isinstance(data, dict):
        raise ValueError("Yanıt JSON nesnesi olmalı")
    return data


def check_suggestion(image: Image.Image, label: str, active: Callable[[], bool]) -> tuple[bool, str] | None:
    """Kurulumda yalnızca kırmızı kutulu kesiti gönder. Hatalı yanıtta seçimi koru."""
    if not get_settings().setup_check_active or not active():
        return None
    encoded = _encode(image)
    prompt = (
        f'An automatic detector, which is often wrong, labelled the object inside the red box as "{label}". '
        'Look at the object itself, not at things next to it. First name what it really is, then decide whether '
        'the label is correct. A partly visible, dark or blurry object of that kind is still correct. '
        'Return ONLY JSON: {"object": "what it is, in Turkish, at most 4 words", "correct": true or false}'
    )

    def ask(item_settings: Settings | None) -> tuple[bool, str] | None:
        if not active():
            return None
        text = _chat(encoded, prompt, 200, cloud_max_tokens=200, item_settings=item_settings)
        if not isinstance(text, str) or vlm_budget_exhausted():
            return None
        try:
            data = _json_object(text)
        except (ValueError, RecursionError):
            return None
        if type(data.get("correct")) is not bool or not isinstance(data.get("object"), str):
            return None
        # Eşya modeli Türkçe adın içine Çince karakter karıştırabiliyor ("ceviz形装饰容器"). Yalnızca Latin harfleri kalsın.
        printable = "".join(
            c if c.isprintable() and (not c.isalpha() or unicodedata.name(c, "").startswith("LATIN ")) else " "
            for c in data["object"])
        name = " ".join(printable.split())[:40].rstrip()
        return (data["correct"], name) if name else None

    return _ask_item(ask, retries=1, retry_main=False)


def missing_items_question(items: list[str], anchors: list[str]) -> str:
    return (
        f"Candidate items: {json.dumps(items, ensure_ascii=False)}. "
        f"Allowed anchors (supporting surfaces): {json.dumps(anchors, ensure_ascii=False)}. "
        "Look ONLY for the listed items. Include an item ONLY if it is clearly visible and you can "
        "clearly see it resting on exactly one listed surface, either directly or on top of other "
        "objects resting on that surface. Mere overlap in the image is not evidence of support. "
        "Omit anything unseen, unclear, on the floor, hanging, held or worn by a person. "
        "Never guess. If unsure about the item or its support, omit it. "
        'Return ONLY a JSON object {"<item>": "<anchor>"} using the exact labels from the lists. '
        "If nothing qualifies, return {}."
    )


def parse_missing_items(text: str, allowed_items: list[str], allowed_anchors: list[str]) -> dict[str, str] | None:
    """Bozuk yanıtta None, geçerli ama eşleşmesiz yanıtta boş sözlük döndür."""
    if not isinstance(text, str):
        return None
    text = strip_thinking(text)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start or "<think>" in text.casefold() or "[" in text[:start] or text.startswith('"'):
        return None
    try:
        pairs = json.loads(text[start:end + 1])
    except (ValueError, RecursionError):
        return None
    if not isinstance(pairs, dict):
        return None
    items = {label.casefold(): label for label in allowed_items}
    anchors = {label.casefold(): label for label in allowed_anchors}
    result = {}
    for key, value in pairs.items():
        if not isinstance(key, str) or not isinstance(value, str):
            return None
        item = items.get(key.casefold())
        anchor = anchors.get(value.casefold())
        if item and anchor:
            result[item] = anchor
    return result


def find_missing_items(
    image: Image.Image, items: list[str], anchors: list[str], *, retries: int = 1,
) -> dict[str, str]:
    """Adayları tek istekte sor. Geçerli bir boş yanıtı yeniden deneme."""
    if not items or not anchors:
        return {}
    try:
        encoded = _encode(resize_for_inference(image, MAX_SIDE)[0])
        prompt = missing_items_question(items, anchors)

        def ask(item_settings: Settings | None) -> dict[str, str] | None:
            text = _chat(encoded, prompt, 256, item_settings=item_settings)
            return parse_missing_items(text, items, anchors) if text else None

        result = _ask_item(ask, retries)
        if result is not None:
            return result
    except JobTimeoutException:
        raise
    except Exception as exc:
        # İsteğe bağlı taramadaki bir hata diğer tespitlerin kaydını engellemesin.
        log.warning("Eksik eşya taraması başarısız oldu (%s)", type(exc).__name__)
    log.warning("Eksik eşya taramasında VLM'den geçerli yanıt alınamadı")
    return {}


def crop_region(image: Image.Image, box: Box, pad_frac: float = 0.08, max_side: int = MAX_SIDE) -> Image.Image:
    """İnce yazıları korumak için önce orijinal fotoğraftan kırp, sonra küçült."""
    dx, dy = box.w * pad_frac, box.h * pad_frac
    left, top = max(0, math.floor(box.x1 - dx)), max(0, math.floor(box.y1 - dy))
    right = min(image.width, math.ceil(box.x2 + dx))
    bottom = min(image.height, math.ceil(box.y2 + dy))
    if left >= right or top >= bottom:
        raise ValueError("Kesit görüntünün dışında veya boş")
    return resize_for_inference(image.crop((left, top, right, bottom)), max_side)[0]


def reference_sample(ordered: list[T], count: int = 4) -> list[T]:
    """Sıralı referanslardan ilk ve son dahil en çok `count` tanesini eşit aralıklarla seç."""
    if len(ordered) <= count:
        return ordered
    return [ordered[round(i * (len(ordered) - 1) / (count - 1))] for i in range(count)]


def _reference_json(text: str) -> dict:
    if not isinstance(text, str):
        raise ValueError("Referans yanıtı metin olmalı")
    return _json_object(text)


def parse_reference_box(text: str, size: tuple[int, int]) -> Box | None:
    """Geçerli ret için None, bozuk yanıt için ValueError. Kutuyu özgün fotoğrafa taşı."""
    data = _reference_json(text)
    if data.get("found") is False:
        return None
    confidence = data.get("confidence")
    if data.get("found") is not True or type(confidence) not in (int, float) or not 0 <= confidence <= 100:
        raise ValueError("Geçersiz tespit veya güven puanı")
    if confidence < 80:
        return None
    coords = data.get("box")
    # Kapalı aralık denetimi NaN ve sonsuz değerleri de dışlar. bool bir koordinat değildir.
    if not isinstance(coords, list) or len(coords) != 4 or not all(
        type(n) in (int, float) and 0 <= n <= 1000 for n in coords
    ):
        raise ValueError("Geçersiz referans kutusu")
    x1, y1, x2, y2 = coords
    if x2 <= x1 or y2 <= y1:
        raise ValueError("Boş veya ters referans kutusu")
    w, h = size
    if (x2 - x1) * w / 1000 < 8 or (y2 - y1) * h / 1000 < 8:
        return None
    return Box(x1 * w / 1000, y1 * h / 1000, x2 * w / 1000, y2 * h / 1000)


def parse_reference_match(text: str) -> bool:
    same = _reference_json(text).get("same")
    if type(same) is not bool:
        raise ValueError("Referans karşılaştırması doğru veya yanlış olmalı")
    return same


class ReferenceSearchError(RuntimeError):
    """Arama tamamlanamadı. Ölçümde geçerli bir ret olarak sayılmamalı."""


class _ItemModelError(RuntimeError):
    """Referans aramasına ana modelle baştan devam et."""


def _reference_request(
    s: Settings, parts: list[str | Image.Image], parse: Callable[[str], T], usage: cloud_ai.TokenUsage | None,
    *, item: bool, attempts: int,
) -> T:
    """Doğrudan ana modelle çalışırken yalnızca bozuk yanıtı aynı görsellerle yinele."""
    content = [
        {"type": "text", "text": part} if isinstance(part, str) else
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_encode(part)}"}}
        for part in parts
    ]
    for _ in range(attempts):
        if vlm_budget_exhausted() or (timeout := _request_timeout(item=item)) <= 0:
            raise ReferenceSearchError("VLM süre bütçesi doldu")
        if item and _item_disabled():
            raise _ItemModelError
        try:
            text = ask_parts(s, content, max_tokens=1024, timeout=timeout, usage=usage)
            if vlm_budget_exhausted():
                raise ReferenceSearchError("VLM süre bütçesi doldu")
            return parse(text)
        except JobTimeoutException:
            raise
        except REQUEST_ERRORS as exc:
            if item:
                raise _ItemModelError from None
            if not isinstance(exc, (ValueError, RecursionError)):
                raise
    raise ReferenceSearchError("VLM'den geçerli yanıt alınamadı")


def find_reference(
    image: Image.Image, name: str, references: list[Image.Image], *, usage: cloud_ai.TokenUsage | None = None,
) -> Box | None:
    """Önce odada ara, sonra adayın kesitini aynı referanslarla doğrula. Fotoğraflar yalnızca açık bulut izniyle dışarı
    gider, `VLM_PROVIDER=ollama` iken iki soruyu da yerel model yanıtlar."""
    s = get_settings()
    if not s.reference_search_active or not references or not name:
        return None
    local = s.vlm_provider == "ollama"
    refs = reference_sample(references, LOCAL_REFERENCES) if local else reference_sample(references)
    item_settings = _item_settings(s)
    # Yerel model sıcaklık 0'da aynı bozuk yanıtı yeniden verir, ikinci deneme yalnızca süre harcar.
    attempts = 1 if local else 2

    def read_box(text: str) -> Box | None:
        # 8B bulamadığında JSON yerine çoğu kez yalnızca "false" yazıyor. Bu geçerli bir rettir.
        if local and text.strip().casefold() == "false":
            return None
        return parse_reference_box(text, image.size)

    def locate(settings: Settings, *, item: bool) -> Box | None:
        if vlm_budget_exhausted():
            raise ReferenceSearchError("VLM süre bütçesi doldu")
        return _reference_request(settings, [
            f"REFERENCE: the user's own {name}.",
            *(resize_for_inference(ref, 512)[0] for ref in refs),
            "ROOM photo:",
            item_photo(image) if item else resize_for_inference(image, 2048)[0],
            f"Is this SAME individual {name} visible in the ROOM photo? The angle, distance and lighting may differ. "
            f"Another {name} of a different color, shape, brand or pattern does NOT count: compare the details. "
            "If you are not sure it is the same one, answer false. "
            'Return ONLY JSON: {"found": true or false, "confidence": 0-100, "box": [x1, y1, x2, y2]} '
            "where box is the object in the ROOM photo in 0-1000 normalized coordinates, or null if not found.",
        ], read_box, usage, item=item, attempts=1 if item_settings else attempts)

    try:
        if item_settings is None:
            box = locate(s, item=False)
        else:
            try:
                box = locate(item_settings, item=True)
            except _ItemModelError:
                _record_item_result(False)
                box = locate(s, item=False)
            else:
                _record_item_result(True)  # geçerli ret de başarıdır
        if box is None:
            return None
        # Onayı her zaman ana model verir. Eşya modeli aramada hiç kaçırmadı ama kendi bulduğunu onaylarken aynı 14
        # doğru karede beş turda 11-13 bildi, ana model beşinde de 14 bildi. Onay yalnızca aday bulununca gerekir.
        same = _reference_request(s, [
            f"REFERENCE photo(s) of the user's own {name}:",
            *(resize_for_inference(ref, 768)[0] for ref in refs),
            "CANDIDATE cut from another photo:",
            crop_region(image, box, pad_frac=0.15, max_side=768),
            f"Decide whether the CANDIDATE is the same individual {name} as the REFERENCE, not just the same kind "
            "of object. First compare color, shape and proportions, lid or buttons, logo or pattern. "
            "Ignore differences explained by angle, distance, blur or lighting. "
            'Return ONLY JSON: {"differences": "short list of real differences or none", "same": true or false}',
        ], parse_reference_match, usage, item=False, attempts=attempts)
        return box if same is True else None
    except (JobTimeoutException, ReferenceSearchError):
        raise
    except Exception as exc:
        # Sağlayıcı yanıtında hassas veri olabilir.
        raise ReferenceSearchError(f"Referans araması başarısız oldu ({type(exc).__name__})") from None


def needs_vertical_rotation(image: Image.Image, min_ratio: float = 1.15) -> bool:
    """Dikey sırtlarda parlaklık soldan sağa daha hızlı değişir."""
    if image.width < 2 or image.height < 2:
        return False
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    gx = float(np.mean(np.abs(np.diff(gray, axis=1))))
    gy = float(np.mean(np.abs(np.diff(gray, axis=0))))
    if gy <= 1e-6:
        return False
    return gx / gy >= min_ratio


def split_wide_strip(image: Image.Image, max_side: int = MAX_SIDE) -> list[Image.Image]:
    """MAX_SIDE'a küçültülürken yazı kaybedecek geniş raf şeridini soldan sağa örtüşen 2-3 parçaya böl.
    Genişliği zaten max_side içindeki veya dar şerit aynen döner: gereksiz bölme sırtları kesip VLM çağrısını artırır."""
    ratio = image.width / max(image.height, 1)
    if image.width <= max_side or ratio <= WIDE_STRIP_RATIO:
        return [image]
    count = 2 if ratio <= 2 * WIDE_STRIP_RATIO else 3
    width = image.width / (count - (count - 1) * STRIP_OVERLAP)
    starts = [i * width * (1 - STRIP_OVERLAP) for i in range(count)]
    return [
        image.crop((math.floor(x), 0, min(image.width, math.ceil(x + width)), image.height)) for x in starts
    ]


def merge_titles(parts: list[list[str]]) -> list[str]:
    """Parçaların başlıklarını sırayla birleştir. Örtüşme payında ikinci kez okunan başlığı ele."""
    merged: dict[str, str] = {}
    for title in (title for titles in parts for title in titles):
        merged.setdefault(" ".join(normalize(title).split()) or title, title)
    return list(merged.values())


def _spine_parts(image: Image.Image, box: Box, pad_frac: float, orientation: str) -> list[Image.Image]:
    """Önce orijinal çözünürlükte böl, sonra her parçayı ayrı küçült: yazılar daha büyük kalır."""
    strip = crop_region(image, box, pad_frac, max_side=0)
    parts = split_wide_strip(strip) if orientation == "shelf" else [strip]
    return [resize_for_inference(part, MAX_SIDE)[0] for part in parts]


def has_vertical_spines(image: Image.Image, box: Box, pad_frac: float = 0.08) -> bool:
    """Raf şeridinde döndürülerek okunan dikey sırt var mı? Varsa ikinci yönü denemek anlamlıdır."""
    try:
        return any(needs_vertical_rotation(part) for part in _spine_parts(image, box, pad_frac, "shelf"))
    except ValueError:
        return False


def spine_question(orientation: str = "stack") -> str:
    order = (
        "Scan the entire shelf from TOP to BOTTOM and LEFT to RIGHT. Read vertical spines from LEFT to RIGHT."
        if orientation == "shelf" else "Read the stack from TOP to BOTTOM."
    )
    return (
        f"{order} Transcribe every readable book title exactly as printed on the spine, in order. "
        "List each book at most once. Do not guess or invent titles from blurry, cut-off or unreadable spines. "
        'Return ONLY a JSON array of strings ["..."]. If no titles are readable, return [].'
    )


def _recover_titles(body: str) -> list[str] | None:
    """Kapanış ayracı gelmeden kesilen dizinin tamamlanmış dizelerini kurtar, yarım kalan son dizeyi atla.
    Kesilme dışındaki bozukluklarda (dize olmayan öğe, fazladan virgül) None."""
    decoder = json.JSONDecoder()
    titles: list[str] = []
    rest = body[1:].lstrip()
    while rest:
        if not rest.startswith('"'):
            return None
        try:
            title, end = decoder.raw_decode(rest)
        except ValueError:
            break
        titles.append(title)
        rest = rest[end:].lstrip()
        if rest and not rest.startswith(","):
            return None
        rest = rest[1:].lstrip()
    return [title for title in titles if title.strip()] or None


def _parse_spines(text: str) -> list[str] | None:
    """None bozuk yanıttır, [] ise geçerli bir negatif sonuçtur."""
    if not isinstance(text, str):
        return None
    text = strip_thinking(text)
    start, end = text.find("["), text.rfind("]")
    if start < 0 or "{" in text[:start] or "<think>" in text:
        return None
    try:
        titles = json.loads(text[start:end + 1])
    except ValueError:
        # num_predict sınırı yanıtı yarıda kesmiş olabilir. Sıcaklık 0 iken yeniden sormak aynı kesik yanıtı verir.
        titles = _recover_titles(text[start:])
        if titles is None:
            return None
    if not all(isinstance(title, str) for title in titles):
        return None
    return [title.strip() for title in titles if title.strip()]


def parse_spine_list(text: str) -> list[str]:
    return _parse_spines(text) or []


def _read_titles(encoded: str, prompt: str, retries: int, usage: cloud_ai.TokenUsage | None) -> list[str]:
    for _ in range(retries + 1):
        text = _chat(encoded, prompt, 512, repeat_penalty=1.2, usage=usage)
        titles = _parse_spines(text) if text else None
        if titles is not None:
            return titles
    log.warning("Kitap sırtı okumasında VLM'den geçerli yanıt alınamadı")
    return []


def read_book_spines(
    image: Image.Image, box: Box, catalog: list[str], *, orientation: str = "stack",
    pad_frac: float = 0.08, retries: int = 1, reverse: bool = False,
    usage: cloud_ai.TokenUsage | None = None,
) -> list[str]:
    """Yalnızca Vision boşaltıldıktan sonra çağrılır. Tam fotoğrafı asla yedek olarak gönderme.
    Dikey sırtlı raf şeridi saat yönünün tersine 90° döndürülür. `reverse`: yalnızca dikey sırtlı parçaları bu kez
    saat yönünde döndürüp oku. VLM kataloğu görmediği için ikinci yöne eşleşmeye bakan çağıran karar verir."""
    if not catalog and (orientation != "shelf" or not book_listing_enabled(get_settings())):
        return []
    encoded = []
    try:
        for part in _spine_parts(image, box, pad_frac, orientation):
            if orientation == "shelf" and needs_vertical_rotation(part):
                part = part.rotate(-90 if reverse else 90, expand=True)
            elif reverse:
                continue  # yatay parça ilk okumada zaten bu haliyle gönderildi
            encoded.append(_encode(part))
    except ValueError:
        return []
    prompt = spine_question(orientation)
    readings = [_read_titles(part, prompt, retries, usage) for part in encoded]
    return readings[0] if len(readings) == 1 else merge_titles(readings)


def book_listing_enabled(s: Settings) -> bool:
    return s.vlm_enabled and s.vlm_provider == "openai_compat"


def clean_book_candidates(
    lines: list[SpineLine], seen_at: datetime, *, usage: cloud_ai.TokenUsage | None = None,
) -> list[dict]:
    """Bütün kareler için yalnızca numaralı metni gönder. Ağ hatası taramayı düşürmez."""
    s = get_settings()
    if not lines or not book_listing_enabled(s):
        return []
    messages = [{"role": "user", "content": book_prompt(lines)}]
    for _ in range(2):
        if vlm_budget_exhausted() or (timeout := _request_timeout()) <= 0:
            return []
        try:
            text = cloud_ai.chat_completion(
                messages, model=s.cloud_vlm_model, temperature=0, max_tokens=4096,
                timeout=timeout, settings=s, usage=usage,
            )
            if vlm_budget_exhausted():
                return []
            return parse_book_candidates(strip_thinking(text or ""), lines, seen_at)
        except (ValueError, RecursionError):
            continue
        except JobTimeoutException:
            raise
        except Exception as exc:
            log.warning("Kitap listesi isteği başarısız oldu (%s)", type(exc).__name__)
            return []
    log.warning("Kitap listesi için geçerli yanıt alınamadı")
    return []

"""Aynı istemi paylaşan iki mobilyayı ("Yatağım", "Arkadaşımın yatağı") saklanan karelerinden ayırt et.

İki oda videosundaki 45 yatak kutusunda DINOv2 yazı tura düzeyindeydi (%50-65). Ana bulut modeline aynı soruyu iki ayrı
biçimde sorup yalnızca aynı cevabı kabul etmek 131 kutunun 114'ünde karar verdi, 108'i doğruydu.
Bütün kareler yerel modelin bağlamına sığmaz. Orada her kutu A ve B yer değiştirerek iki kez tek başına sorulur."""

import logging
from collections.abc import Sequence
from contextlib import nullcontext
from typing import NamedTuple

from PIL import Image, ImageDraw, ImageFont

from ..config import Settings
from ..media import open_media_image, resolve_media_path
from ..models import Anchor
from ..spatial import SAME_OBJECT_IOU, Box, box_iou
from ..textmatch import prompt_list
from . import vlm
from .notes import _jpeg, _json, _resize
from .vision import Detection, JobTimeoutException

log = logging.getLogger(__name__)
SIDE = 768
MAX_FRAMES = 10
SECONDS = 45
LOCAL_SECONDS = 200  # yerel model tek tek yanıtlar (soru başına 2-3 sn), bütün mobilya türleri bu süreyi paylaşır

# Ölçülen istemler yatak içindir. Diğer türlerde yalnızca bakılacak parçalar değişir.
CUES = {"bed": ("Bedding and small objects", "the headboard, the bed frame")}
DEFAULT_CUES = ("Small objects on and around it", "its shape, colour and material")

BATCH = """{Noun} A and {noun} B stand in the same room. The NEW photos are frames of one video of that room, in time order. Red numbered boxes mark {noun}s, one {noun} can appear in many frames and both {noun}s can appear in one frame.
Decide for every numbered box whether it is {noun} A or {noun} B. {changing} change from day to day, so rely on {parts}, the walls, curtains and the furniture next to it. Use the camera movement between neighbouring frames. Two boxes in the same frame are usually different {noun}s.
Return ONLY JSON: {{"<box number>": "A" or "B" or "unsure"}} for every box."""

SINGLE = """The photos show the same room. {Noun} A and {noun} B are two different {noun}s. Is the {noun} inside the red box in the NEW photo {noun} A or {noun} B? {changing} change from day to day, so rely on {parts}, the walls, curtains and the furniture next to it. Return ONLY JSON: {{"choice": "A" or "B" or "unsure"}}"""


class Candidate(NamedTuple):
    frame: int
    dets: tuple[int, ...]  # aynı nesnenin tespitleri, güveni yüksek olan başta
    box: Box


def candidate_boxes(frame: int, dets: Sequence[Detection], prompts: Sequence[str]) -> list[Candidate]:
    """Örtüşen kutular tek nesnedir: bir kez sorulur, karar hepsine uygulanır."""
    free = sorted((i for i, d in enumerate(dets) if d.prompt in prompts), key=lambda i: (-dets[i].conf, i))
    result = []
    while free:
        lead = free[0]
        same = [i for i in free if i == lead or box_iou(dets[lead].box, dets[i].box) >= SAME_OBJECT_IOU]
        free = [i for i in free if i not in same]
        result.append(Candidate(frame, tuple(same), dets[lead].box))
    return result


def read_batch(text: str, count: int) -> list[str | None]:
    """Kutu sırasına göre "A", "B" veya kararsız için None."""
    data = _json(text)
    values = [data.get(str(n)) for n in range(1, count + 1)] if isinstance(data, dict) else [None] * count
    return [v if v in ("A", "B") else None for v in values]


def read_single(text: str) -> str | None:
    data = _json(text)
    value = data.get("choice") if isinstance(data, dict) else None
    return value if value in ("A", "B") else None


def agreed(batch: Sequence[str | None], single: Sequence[str | None]) -> list[int | None]:
    """İki soru aynı mobilyayı gösteriyorsa sırası (0 veya 1). Tek soruda A ve B yer değiştirmiştir."""
    return [
        "AB".index(b) if b is not None and s is not None and b != s else None
        for b, s in zip(batch, single, strict=True)
    ]


def _contained(a: Box, b: Box) -> bool:
    width = min(a.x2, b.x2) - max(a.x1, b.x1)
    height = min(a.y2, b.y2) - max(a.y1, b.y1)
    smaller = min(a.w * a.h, b.w * b.h)
    return smaller > 0 and width > 0 and height > 0 and width * height >= 0.5 * smaller


def drop_conflicts(candidates: Sequence[Candidate], sides: Sequence[int | None]) -> list[int | None]:
    """Aynı karede ayrı duran iki kutu aynı mobilya olamaz, ikisini de bırak. İç içe kutular parça olabilir."""
    result = list(sides)
    for i, a in enumerate(candidates):
        for j, b in enumerate(candidates[:i]):
            if (a.frame == b.frame and sides[i] is not None and sides[i] == sides[j]
                    and not _contained(a.box, b.box)):
                result[i] = result[j] = None
    return result


def _photo(image: Image.Image, boxes: Sequence[tuple[Box, str]]) -> dict:
    scale = SIDE / max(image.size)
    frame = _resize(image, SIDE)
    draw = ImageDraw.Draw(frame)
    font = ImageFont.load_default(size=22)
    for box, label in boxes:
        x1, y1, x2, y2 = (round(v * scale) for v in (box.x1, box.y1, box.x2, box.y2))
        draw.rectangle((x1, y1, max(x1, x2), max(y1, y2)), outline="red", width=4)
        if label:
            width = round(draw.textlength(label, font=font)) + 8
            x, y = min(x1, frame.width - width), min(y1, frame.height - 26)
            draw.rectangle((x, y, x + width, y + 26), fill="red")
            draw.text((x + 4, y), label, fill="white", font=font)
    return _jpeg(frame)


def _reference(anchor: Anchor, media_dir: str) -> dict | None:
    path = resolve_media_path(anchor.image_path, media_dir) if anchor.image_path and anchor.bbox else None
    if path is None:
        return None
    try:
        with open_media_image(path) as image:
            return _photo(image, [(Box(*anchor.bbox), "")])
    except (OSError, TypeError, ValueError) as exc:
        log.warning("mobilya %s karesi okunamadı (%s)", anchor.id, type(exc).__name__)
        return None


def _text(value: str) -> dict:
    return {"type": "text", "text": value}


def _ask(settings: Settings, content: list[dict], tokens: int) -> str:
    if (timeout := vlm._request_timeout()) <= 0:
        raise TimeoutError
    return vlm.ask_parts(settings, content, max_tokens=tokens, timeout=timeout)


def _resolve_group(
    images: Sequence[Image.Image], candidates: list[Candidate], references: Sequence[dict], noun: str, settings: Settings,
) -> list[int | None]:
    changing, parts = CUES.get(noun, DEFAULT_CUES)
    words = {"noun": noun, "Noun": noun.capitalize(), "changing": changing, "parts": parts}
    first, second = references
    failures: list[str] = []

    def batch() -> list[dict]:
        content = [_text(f"Reference photo of {noun} A (inside the red box):"), first,
                   _text(f"Reference photo of {noun} B (inside the red box):"), second]
        for number, frame in enumerate(sorted({c.frame for c in candidates}), 1):
            boxes = [(c.box, str(i)) for i, c in enumerate(candidates, 1) if c.frame == frame]
            content += [_text(f"NEW photo {number}:"), _photo(images[frame], boxes)]
        return [*content, _text(BATCH.format(**words))]

    def single(c: Candidate, a: dict, b: dict) -> list[dict]:
        return [_text(f"Photo of {noun} A (inside the red box):"), a, _text(f"Photo of {noun} B (inside the red box):"), b,
                _text("NEW photo:"), _photo(images[c.frame], [(c.box, "")]), _text(SINGLE.format(**words))]

    def ask_twice(c: Candidate) -> tuple[str | None, str | None]:
        straight = read_single(_ask(settings, single(c, first, second), 60))
        return (straight, read_single(_ask(settings, single(c, second, first), 60))) if straight else (None, None)

    def answer(pool, future, read, empty):
        try:
            result = pool.result(future)
            return read(result) if result is not None else empty
        except JobTimeoutException:
            raise
        except Exception as exc:
            failures.append(type(exc).__name__)
            return empty

    # İkinci soruda sıra terstir: model ilk gösterilen mobilyaya eğilim gösterirse iki cevap çelişir ve kutu atanmaz.
    if settings.vlm_provider == "ollama":
        with vlm.VlmPool(1) as pool:
            pairs = [pool.submit(ask_twice, c) for c in candidates]
            batch_sides, single_sides = zip(*(answer(pool, future, tuple, (None, None)) for future in pairs))
    else:
        with vlm.vlm_budget(SECONDS), vlm.VlmPool(8) as pool:
            count = len(candidates)
            whole = pool.submit(_ask, settings, batch(), 500)
            each = [pool.submit(_ask, settings, single(c, second, first), 60) for c in candidates]
            batch_sides = answer(pool, whole, lambda text: read_batch(text, count), [None] * count)
            single_sides = [answer(pool, future, read_single, None) for future in each]
    if failures:
        log.warning("%s ayırt edilirken %d soru yanıtsız kaldı (%s)", noun, len(failures), failures[0])
    return drop_conflicts(candidates, agreed(batch_sides, single_sides))


def resolve_twins(
    frames: Sequence[tuple[Image.Image, Sequence[Detection]]], groups: dict[str, list[Anchor]], settings: Settings,
) -> list[dict[int, int]]:
    """Her kare için tespit sırası → çapa kimliği. Karar verilemeyen kutu sonuçta yer almaz."""
    if not settings.twin_anchors_active:
        return [{} for _ in frames]
    with vlm.vlm_budget(LOCAL_SECONDS) if settings.vlm_provider == "ollama" else nullcontext():
        return _resolve_groups(frames, groups, settings)


def _resolve_groups(
    frames: Sequence[tuple[Image.Image, Sequence[Detection]]], groups: dict[str, list[Anchor]], settings: Settings,
) -> list[dict[int, int]]:
    result: list[dict[int, int]] = [{} for _ in frames]
    for prompt, group in groups.items():
        if len(group) != 2 or all(a.embedding is not None for a in group):
            continue
        prompts = prompt_list(prompt)
        found = [candidate_boxes(i, dets, prompts) for i, (_, dets) in enumerate(frames)]
        candidates = [c for row in [r for r in found if r][:MAX_FRAMES] for c in row]
        if not candidates:
            continue
        pair = sorted(group, key=lambda a: a.id)
        references = [_reference(a, settings.media_dir) for a in pair]
        if None in references:
            continue
        try:
            sides = _resolve_group([image for image, _ in frames], candidates, references, prompts[0], settings)
        except JobTimeoutException:
            raise
        except Exception as exc:  # ayırt edilemeyen mobilya taramayı düşürmesin
            log.warning("%s mobilyaları ayırt edilemedi (%s)", prompts[0], type(exc).__name__)
            continue
        for candidate, side in zip(candidates, sides, strict=True):
            if side is not None:
                result[candidate.frame].update(dict.fromkeys(candidate.dets, pair[side].id))
        log.info("%s: %d kutunun %d tanesi ayırt edildi", prompts[0], len(candidates), sum(s is not None for s in sides))
    return result

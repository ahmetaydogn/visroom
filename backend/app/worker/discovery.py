"""Oda taslağı için yalnızca yerel YOLOE ile öneri üretimi."""

import logging
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from PIL import Image
from sqlalchemy import func, select

from ..config import get_settings
from ..db import SessionLocal
from ..drafts import DraftFiles, SimilarItem, Suggestion
from ..gpulock import gpu_lock, unload_ollama_if_loaded
from ..kesfet import dedupe_room_anchors
from ..kinds import ANCHOR_KINDS, DEFAULT_MIN_CONFIDENCE, ITEM_KINDS, Kind
from ..media import mask_local_paths, open_media_image
from ..models import Anchor, Item, ItemReference
from ..spatial import SAME_OBJECT_IOU, Box, box_iou, is_edge_clipped
from ..textmatch import prompt_list
from .vision import (
    LOW_RES_SIDE, TV_STAND_PROMPTS, Detection, Vision, find_tv_stand, resize_for_inference, scale_box, with_tv_stand,
)

MIN_ITEM_AREA = 0.001  # fotoğrafın binde birinden küçük kesitleri kullanıcı seçsin
MAX_ITEMS = 3
DISTRACTORS = {"monitor", "lamp", "keyboard", "person", "book", "television", "window", "door"}
# Desenli halı büyük karede yatak sanılıyor. Aynı kare 640 px'te halı görünüyor: salonda 20 yanlış yatağın 20'si
# elendi, gerçek yatakların 50'sinden 47'si kaldı. "carpet" istemini büyük kareye eklemek yalnızca 1/14 düzeltti.
BED_CHECK = ["bed", "carpet", "rug", "sofa", "couch", "desk"]
log = logging.getLogger(__name__)


@dataclass
class PhotoDetections:
    width: int
    height: int
    detections: list[Detection]


def prompt_owners(kinds: tuple[Kind, ...]) -> dict[str, Kind]:
    """Ortak istemleri tek türe ver. Aynı eşyanın iki ayrı türden önerilmesini önle."""
    result = {}
    for kind in kinds:
        words = prompt_list(kind.detector_prompt)
        if DISTRACTORS.intersection(words) or result.keys() & set(words):
            continue
        result.update(dict.fromkeys(words, kind))
    return result


ANCHORS = prompt_owners(ANCHOR_KINDS)
ITEMS = prompt_owners(ITEM_KINDS)
THRESHOLDS = {word: kind.min_confidence for word, kind in (ANCHORS | ITEMS).items()}
THRESHOLDS.update(dict.fromkeys(DISTRACTORS, DEFAULT_MIN_CONFIDENCE))
PROMPTS = sorted(THRESHOLDS)


def unique_boxes(photo: PhotoDetections) -> list[Detection]:
    # Kutu karşılaştırması yalnızca aynı karede anlamlı. Kimliğe sıra ekleyerek
    # aynı istemin farklı nesnelerini de kesfet'in ortak süzgecinden geçir.
    candidates = {
        f"{d.prompt}:{i}": d for i, d in enumerate(photo.detections)
        if d.prompt in THRESHOLDS and d.conf >= THRESHOLDS[d.prompt] and d.box.w and d.box.h
    }
    kept = dedupe_room_anchors(
        {k: d.box for k, d in candidates.items()}, {k: d.conf for k, d in candidates.items()}, SAME_OBJECT_IOU,
    )
    return [candidates[k] for k in kept]


def _preselect(d: Detection, photo: PhotoDetections, kind: Kind) -> bool:
    if kind.preselect_confidence is None or d.conf < kind.preselect_confidence:
        return False
    if kind in ANCHOR_KINDS:
        return True  # Büyük mobilyalar çoğu çekimde kadrajın dışına taşar.
    box = d.box
    sideways = Box(box.y1, box.x1, box.y2, box.x2)
    return (not is_edge_clipped(box, photo.height) and not is_edge_clipped(sideways, photo.width)
            and box.w * box.h >= MIN_ITEM_AREA * photo.width * photo.height)


def select_suggestions(
    photos: list[PhotoDetections], existing_anchors: tuple[str, ...] = (),
    existing_items: tuple[tuple[int, str, str, int], ...] = (),
) -> list[Suggestion]:
    """Her türde mobilya için en güvenli kutuyu, eşyalar için en kalabalık kareyi kullan."""
    groups: dict[Kind, dict[int, list[Detection]]] = defaultdict(lambda: defaultdict(list))
    for index, photo in enumerate(photos):
        for detection in unique_boxes(photo):
            kind = ANCHORS.get(detection.prompt) or ITEMS.get(detection.prompt)
            if kind:
                groups[kind][index].append(detection)

    occupied = {word for prompt in existing_anchors for word in prompt_list(prompt)}
    result = []
    for kind in (*ANCHOR_KINDS, *ITEM_KINDS):
        if kind not in groups:
            continue
        frames = groups[kind]
        crowded = max(frames, key=lambda i: (len(frames[i]), frames[i][0].conf))
        words = set(prompt_list(kind.detector_prompt))
        item = kind in ITEM_KINDS
        if item:
            similar = [
                SimilarItem(id=item_id, name=name, reference_count=count)
                for item_id, name, prompt, count in existing_items if words.intersection(prompt_list(prompt))
            ]
            index = crowded
            chosen = frames[index][:MAX_ITEMS]
        else:
            if words & occupied:
                continue
            similar = []
            index = max(frames, key=lambda i: frames[i][0].conf)
            chosen = frames[index][:1]
        names = Counter()
        for number, detection in enumerate(chosen, 1):
            box = detection.box
            name = "Su şişesi" if kind.type == "bottle" and detection.prompt != "thermos" else kind.name
            names[name] += 1
            result.append(Suggestion(
                key=f"{kind.type}-{number}", category="item" if item else "anchor", type=kind.type,
                name=name if names[name] == 1 else f"{name} {names[name]}",
                detector_prompt=kind.detector_prompt, matched_prompt=detection.prompt,
                photo_index=index, bbox=(box.x1, box.y1, box.x2, box.y2), confidence=detection.conf,
                selected=not similar and _preselect(detection, photos[index], kind),
                seen_count=1 if item else len(frames[crowded]),
                seen_photo_index=crowded if len(frames[crowded]) > len(frames[index]) else None,
                similar_items=similar,
            ))
    return result


@contextmanager
def local_detector():
    with gpu_lock():
        unload_ollama_if_loaded(get_settings().ollama_url)
        vision = Vision()
        try:
            yield vision
        finally:
            vision.unload()


def _without_rug_beds(vision: Vision, image: Image.Image, dets: list[Detection]) -> list[Detection]:
    if not any(d.prompt == "bed" and d.conf >= THRESHOLDS["bed"] for d in dets):
        return dets
    small, scale = resize_for_inference(image, LOW_RES_SIDE)
    beds = [scale_box(d.box, 1 / scale) for d in vision.detect(small, BED_CHECK, imgsz=640) if d.prompt == "bed"]
    return [d for d in dets if d.prompt != "bed" or any(box_iou(d.box, b) >= SAME_OBJECT_IOU for b in beds)]


def detect_photo(vision: Vision, path: Path) -> PhotoDetections:
    with open_media_image(path) as image:
        work, scale = resize_for_inference(image, get_settings().max_image_side)
        found = with_tv_stand(
            _without_rug_beds(vision, work, vision.detect(work, PROMPTS)),
            find_tv_stand(vision, work, "tv stand"), set(TV_STAND_PROMPTS),
            set(ANCHORS) - TV_STAND_PROMPTS,
        )
        detections = []
        for d in found:
            b = scale_box(d.box, 1 / scale)
            # Maskeleri sonraki fotoğrafa taşıma.
            box = Box(max(0, b.x1), max(0, b.y1), min(image.width, b.x2), min(image.height, b.y2))
            detections.append(Detection(d.prompt, box, d.conf))
        return PhotoDetections(image.width, image.height, detections)


def discover_room(draft_id: str) -> None:
    try:
        files = DraftFiles(get_settings().media_dir, draft_id)
        draft = files.load()
        if draft.status != "queued":
            return
        draft.status = "processing"
        files.save(draft)
    except FileNotFoundError:
        return  # Sırada beklerken iptal edildi.
    try:
        with local_detector() as vision:
            photos = [detect_photo(vision, files.file(p.filename)) for p in draft.photos]
        with SessionLocal() as session:
            anchors = tuple(session.scalars(select(Anchor.detector_prompt).where(
                Anchor.room_id == draft.room_id))) if draft.room_id is not None else ()
            items = tuple(session.execute(
                select(Item.id, Item.name, Item.detector_prompt, func.count(ItemReference.id))
                .outerjoin(ItemReference).group_by(Item.id).order_by(Item.id)
            ))
        draft.suggestions = select_suggestions(photos, anchors, items)
        draft.status = "done"
    except Exception as exc:
        log.exception("Oda önerileri hazırlanamadı")
        draft.status = "failed"
        draft.error = mask_local_paths(str(exc) or "Fotoğraflar işlenemedi.", files.root)[:1000]
    try:
        files.save(draft)
    except FileNotFoundError:
        pass  # İş sürerken iptal edilen taslak geri gelmesin.

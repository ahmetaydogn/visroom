"""Oda taslağı için yalnızca yerel YOLOE ile öneri üretimi."""

import logging
import uuid
from collections import Counter, defaultdict
from collections.abc import Generator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from PIL import Image
from sqlalchemy import func, select

from ..config import get_settings
from ..db import SessionLocal
from ..drafts import MAX_VIDEO_FRAMES, Draft, DraftFiles, Photo, SimilarItem, Suggestion
from ..gpulock import gpu_lock, unload_ollama_if_loaded
from ..kesfet import dedupe_room_anchors
from ..kinds import ANCHOR_KINDS, DEFAULT_MIN_CONFIDENCE, ITEM_KINDS, Kind
from ..media import mask_local_paths, open_media_image
from ..models import Anchor, Item, ItemReference
from ..spatial import SAME_OBJECT_IOU, Box, box_iou, is_edge_clipped
from ..textmatch import prompt_list
from .video import extract_keyframes, keyframe_options
from .vision import (
    LOW_RES_SIDE, TV_STAND_PROMPTS, Detection, Vision, find_tv_stand, resize_for_inference, scale_box, with_tv_stand,
)

MIN_ITEM_AREA = 0.001  # fotoğrafın binde birinden küçük kesitleri kullanıcı seçsin
MAX_ITEMS = 3
DISTRACTORS = {"monitor", "lamp", "keyboard", "person", "book", "television", "window", "door"}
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
FURNITURE_PROMPTS = sorted([*ANCHORS, "carpet", "rug"])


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
    """Mobilyada en güvenli kutuyu, eşyada en çok kullanılabilir kesiti veren kareyi seç."""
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
        words = set(prompt_list(kind.detector_prompt))
        item = kind in ITEM_KINDS
        if item:
            similar = [
                SimilarItem(id=item_id, name=name, reference_count=count)
                for item_id, name, prompt, count in existing_items if words.intersection(prompt_list(prompt))
            ]
            index = max(frames, key=lambda i: (min(len(frames[i]), MAX_ITEMS), frames[i][0].conf))
            chosen = frames[index][:MAX_ITEMS]
            seen_count, seen_photo_index = 1, None
        else:
            if words & occupied:
                continue
            similar = []
            index = max(frames, key=lambda i: frames[i][0].conf)
            crowded = max(frames, key=lambda i: (len(frames[i]), frames[i][0].conf))
            chosen = frames[index][:1]
            seen_count = len(frames[crowded])
            seen_photo_index = crowded if seen_count > len(frames[index]) else None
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
                seen_count=seen_count, seen_photo_index=seen_photo_index,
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


def _without_rug_beds(primary: list[Detection], small: list[Detection]) -> list[Detection]:
    """Desenli halı yalnızca büyük karede yatak sanılıyor: 65 salon karesinde 640 px geçişi hiç yanlış yatak vermedi.
    Bu yüzden büyük karedeki yatak küçük karede onay ister, küçük karedeki yatak tek başına yeterlidir."""
    beds = [d.box for d in small if d.prompt == "bed"]
    return [
        d for d in primary if d.prompt != "bed" or any(box_iou(d.box, b) >= SAME_OBJECT_IOU for b in beds)
    ] + small


def detect_photo(vision: Vision, path: Path) -> PhotoDetections:
    with open_media_image(path) as image:
        work, scale = resize_for_inference(image, get_settings().max_image_side)
        primary = vision.detect(work, PROMPTS)
        small, factor = resize_for_inference(work, LOW_RES_SIDE)
        furniture = [
            Detection(d.prompt, scale_box(d.box, 1 / factor), d.conf)
            for d in vision.detect(small, FURNITURE_PROMPTS, imgsz=640) if d.prompt in ANCHORS
        ]
        found = with_tv_stand(
            _without_rug_beds(primary, furniture),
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


def _save_video_frames(files: DraftFiles, draft: Draft) -> Draft:
    """Karelerin hepsi hazır olana kadar taslakta hiçbirini yayımlama."""
    options = keyframe_options(get_settings(), limit=MAX_VIDEO_FRAMES)
    frames = extract_keyframes(files.file(draft.video), stream=True, **options)
    photos = []
    with ExitStack() as rollback, ExitStack() as resources:
        if isinstance(frames, Generator):
            resources.callback(frames.close)  # Erken çıkışta FFmpeg'in geçici klasörünü de kaldır.
        for frame in islice(frames, max(0, options["max_frames"])):
            with closing(frame):
                files.file("draft.json")  # Çıkarma sırasında iptal edildiyse klasörü yeniden oluşturma.
                path = files.directory / f"{uuid.uuid4().hex}.jpg"
                with path.open("xb") as out:
                    rollback.callback(path.unlink, missing_ok=True)
                    frame.save(out, "JPEG", quality=92)
                photos.append(Photo(filename=path.name, width=frame.width, height=frame.height))
        if not photos:
            raise RuntimeError("Videodan okunabilir kare çıkarılamadı.")
        updated = draft.model_copy(update={"photos": photos})
        files.save(updated, update=True)
        rollback.pop_all()
        return updated


def discover_room(draft_id: str) -> None:
    try:
        files = DraftFiles(get_settings().media_dir, draft_id)
        draft = files.load()
        if draft.status != "queued":
            return
        draft.status = "processing"
        files.save(draft, update=True)
    except FileNotFoundError:
        return  # Sırada beklerken iptal edildi.
    try:
        if draft.video:
            draft = _save_video_frames(files, draft)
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
        if not (files.directory / "draft.json").is_file():
            return  # İptal edildi. Açık dosyaların kapanması klasör temizliğinden uzun sürebilir.
        log.exception("Oda önerileri hazırlanamadı")
        draft.status = "failed"
        if draft.video:
            draft.error = ("Video kareleri işlenemedi." if draft.photos else
                           "Videodan okunabilir kare çıkarılamadı. Başka bir video dene.")
        else:
            draft.error = mask_local_paths(str(exc) or "Fotoğraflar işlenemedi.", files.root)[:1000]
    try:
        files.save(draft, update=True)
    except FileNotFoundError:
        pass  # İş sürerken iptal edilen taslak geri gelmesin.

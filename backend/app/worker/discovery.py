"""Oda taslağı için yerel YOLOE ile öneri üretimi ve isteğe bağlı bulut denetimi."""

import logging
import math
from collections import Counter, defaultdict
from collections.abc import Generator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

from PIL import Image, ImageDraw
from sqlalchemy import func, select

from ..config import get_settings
from ..db import SessionLocal
from ..drafts import MAX_VIDEO_FRAMES, Draft, DraftFiles, Suggestion, similar_items
from ..gpulock import gpu_lock, unload_ollama_if_loaded
from ..kesfet import dedupe_room_anchors
from ..kinds import (
    ANCHOR_KINDS, CHECK_LABELS, CHECK_SELECTS, DEFAULT_MIN_CONFIDENCE, ITEM_KINDS, Kind, anchor_entries, renamed_kind,
)
from ..media import frames_file, mask_local_paths, open_media_image
from ..models import Anchor, Item, ItemReference
from ..spatial import SAME_OBJECT_IOU, Box, is_edge_clipped
from ..textmatch import prompt_list
from .notes import SPEECH_FPS, process_note
from .speech import transcribe_sentences
from .video import extract_keyframes, keyframe_options, sample_frames, save_keyframes
from .vision import (
    TV_STAND_PROMPTS, Detection, JobTimeoutException, Vision, detect_furniture, find_tv_stand, resize_for_inference,
    scale_box, with_tv_stand, without_headboards, without_rug_beds,
)
from .vlm import VlmPool, check_suggestion, vlm_budget, vlm_budget_exhausted

MIN_ITEM_AREA = 0.001  # fotoğrafın binde birinden küçük kesitleri kullanıcı seçsin
MAX_ITEMS = 3
CHECK_WORKERS = 8
CHECK_SECONDS = 60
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


def unique_boxes(photo: PhotoDetections) -> list[Detection]:
    # Kutu karşılaştırması yalnızca aynı karede anlamlı. Kimliğe sıra ekleyerek
    # aynı istemin farklı nesnelerini de kesfet'in ortak süzgecinden geçir.
    candidates = {
        f"{d.prompt}:{i}": d for i, d in enumerate(photo.detections)
        if d.prompt in THRESHOLDS and d.conf >= THRESHOLDS[d.prompt] and d.box.w and d.box.h
    }
    kept = set()
    # Üstündeki çanta sandalyenin kutusunu kaplayabilir. Mobilya ile eşya birbirini elemesin, çeldiriciler ikisini de elesin.
    for other in (ITEMS, ANCHORS):
        group = {k: d for k, d in candidates.items() if d.prompt not in other}
        kept.update(dedupe_room_anchors(
            {k: d.box for k, d in group.items()}, {k: d.conf for k, d in group.items()}, SAME_OBJECT_IOU,
        ))
    return [candidates[k] for k in sorted(kept, key=lambda k: (-candidates[k].conf, k))]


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
    photos: list[PhotoDetections], existing_anchors: tuple[str | tuple[str, bool], ...] = (),
    existing_items: tuple[tuple[int, str, str, int], ...] = (),
) -> list[Suggestion]:
    """Mobilyada en güvenli kutuyu, eşyada en çok kullanılabilir kesiti veren kareyi seç."""
    groups: dict[Kind, dict[int, list[Detection]]] = defaultdict(lambda: defaultdict(list))
    for index, photo in enumerate(photos):
        for detection in unique_boxes(photo):
            kind = ANCHORS.get(detection.prompt) or ITEMS.get(detection.prompt)
            if kind:
                groups[kind][index].append(detection)

    occupied = {word for words, _ in anchor_entries(existing_anchors) for word in words}
    result = []
    for kind in (*ANCHOR_KINDS, *ITEM_KINDS):
        if kind not in groups:
            continue
        frames = groups[kind]
        item = kind in ITEM_KINDS
        if item:
            similar = similar_items(kind.detector_prompt, existing_items)
            index = max(frames, key=lambda i: (min(len(frames[i]), MAX_ITEMS), frames[i][0].conf))
            chosen = frames[index][:MAX_ITEMS]
            seen_count, seen_photo_index = 1, None
        else:
            if occupied.intersection(prompt_list(kind.detector_prompt)):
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


def detect_photo(vision: Vision, path: Path) -> PhotoDetections:
    with open_media_image(path) as image:
        work, scale = resize_for_inference(image, get_settings().max_image_side)
        primary = vision.detect(work, PROMPTS)
        furniture = detect_furniture(vision, work, set(ANCHORS))
        found = with_tv_stand(
            without_headboards(without_rug_beds(primary, furniture) + furniture),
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


def _save_video_frames(
    files: DraftFiles, draft: Draft, paths: list[Path] | None = None,
) -> tuple[Draft, dict[float, int]]:
    """Karelerin hepsi hazır olana kadar taslakta hiçbirini yayımlama."""
    options = keyframe_options(get_settings(), limit=MAX_VIDEO_FRAMES)
    source = files.file(draft.video)
    frames = extract_keyframes(source, stream=True, paths=paths, **options)
    photos, originals = [], []
    key_times = {}
    with ExitStack() as rollback, ExitStack() as resources:
        if isinstance(frames, Generator):
            resources.callback(frames.close)  # Erken çıkışta FFmpeg'in geçici klasörünü de kaldır.
        for frame in islice(frames, max(0, options["max_frames"])):
            with closing(frame):
                if "video_time" in frame.info:
                    key_times[frame.info["video_time"]] = len(photos)
                if "video_frame" in frame.info:  # Geçici dosya, sonraki kare istenince silinebilir.
                    originals.append(frame.info["video_frame"].read_bytes())
                photos.append(files.save_frame(frame, rollback))
        if not photos:
            raise RuntimeError("Videodan okunabilir kare çıkarılamadı.")
        if len(originals) == len(photos):
            # Taslaktaki kopyalar yeniden sıkıştırılmıştır. Tarama özgün baytları görmeli, sonuç değişmemeli.
            files.file("draft.json")  # İptal edilen taslak için dosya oluşturma.
            target = frames_file(source)
            rollback.callback(target.unlink, missing_ok=True)
            save_keyframes(target, originals, options)
        updated = draft.model_copy(update={"photos": photos})
        files.save(updated, update=True)
        rollback.pop_all()
        return updated, key_times


def _check_crop(image: Image.Image, box: Box) -> Image.Image:
    """Özgün kareden eşit payla kes, kutuyu son ölçekte çiz."""
    pad = max(box.w, box.h) * 0.40
    left, top = max(0, math.floor(box.x1 - pad)), max(0, math.floor(box.y1 - pad))
    right, bottom = min(image.width, math.ceil(box.x2 + pad)), min(image.height, math.ceil(box.y2 + pad))
    piece = image.crop((left, top, right, bottom))
    side = max(piece.size)
    scale = min(640, max(320, side)) / side
    if scale != 1:
        size = tuple(max(1, round(n * scale)) for n in piece.size)
        piece = piece.resize(size, Image.Resampling.LANCZOS)
    x1, x2 = (min(piece.width - 1, max(0, round((x - left) * scale))) for x in (box.x1, box.x2))
    y1, y2 = (min(piece.height - 1, max(0, round((y - top) * scale))) for y in (box.y1, box.y2))
    ImageDraw.Draw(piece).rectangle((x1, y1, x2, y2), outline="red", width=3)
    return piece


@contextmanager
def _optional_check():
    """Bir kesitin hatası taslağı veya diğer önerileri etkilemesin. Sağlayıcı metnini günlüğe yazma."""
    try:
        yield
    except JobTimeoutException:
        raise
    except Exception as exc:
        log.warning("Öneri denetlenemedi (%s)", type(exc).__name__)


def _check_suggestions(files: DraftFiles, draft: Draft) -> None:
    by_photo = defaultdict(list)
    for suggestion in draft.suggestions:
        by_photo[suggestion.photo_index].append(suggestion)
    active = (files.directory / "draft.json").is_file
    pending = []
    with vlm_budget(CHECK_SECONDS), VlmPool(CHECK_WORKERS) as pool:
        for index, suggestions in by_photo.items():
            if not active() or vlm_budget_exhausted():
                break
            # Aynı yüksek çözünürlüklü fotoğrafı her öneri için yeniden açma.
            with _optional_check(), open_media_image(files.file(draft.photos[index].filename)) as image:
                for suggestion in suggestions:
                    if not active() or vlm_budget_exhausted():
                        break
                    with _optional_check():
                        piece = _check_crop(image, Box(*suggestion.bbox))
                        future = pool.submit(check_suggestion, piece, CHECK_LABELS[suggestion.type], active)
                        pending.append((suggestion, future))

        for suggestion, future in pending:
            with _optional_check():
                result = pool.result(future)
                if result is None:
                    continue
                correct, suggestion.check_object = result
                suggestion.check = "doubt" if correct is False else "ok"
                if correct is False:
                    suggestion.selected = False
                elif suggestion.type in CHECK_SELECTS:
                    suggestion.selected = True


def use_checked_names(suggestions: list[Suggestion], existing_anchors: tuple[str | tuple[str, bool], ...]) -> None:
    """Denetim "koltuk değil, yatak" dediyse ve yatak henüz yoksa öneriyi yatak olarak sun. Tarama istemi değişmez:
    sandalyeyi "stool" ile de aramak gerçek videoda üstündeki çantayı kaybettirdi."""
    occupied = {word for words, _ in anchor_entries(existing_anchors) for word in words}
    present = {s.type for s in suggestions if s.check != "doubt"}
    for s in sorted(suggestions, key=lambda s: -s.confidence):
        kind = renamed_kind(s.type, s.check_object or "") if s.check == "doubt" else None
        if kind is None or kind.type in present or occupied.intersection(prompt_list(kind.detector_prompt)):
            continue
        present.add(kind.type)
        s.renamed_from, s.name, s.type, s.detector_prompt = s.name, kind.name, kind.type, kind.detector_prompt
        s.check, s.selected, s.seen_count, s.seen_photo_index = "ok", True, 1, None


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
        with ExitStack() as resources:
            key_times, speech_frames = {}, []
            if draft.video:
                settings = get_settings()
                paths = None
                if draft.use_speech and settings.setup_note_active:
                    # 4K videoyu çözmek ~14 sn sürüyor. Öneri ve konuşma karelerini tek çözmede çıkar.
                    duration = settings.video_max_candidates / settings.video_sample_fps
                    paths, speech_frames = resources.enter_context(sample_frames(
                        files.file(draft.video), (settings.video_sample_fps, settings.video_max_candidates),
                        (SPEECH_FPS, math.ceil(duration * SPEECH_FPS)),
                    ))
                draft, key_times = _save_video_frames(files, draft, paths)
                if draft.use_speech:
                    try:
                        if settings.setup_note_active:
                            draft.speech = transcribe_sentences(files.file(draft.video), duration)
                        else:
                            draft.speech_failed = True
                    except JobTimeoutException:
                        raise
                    except Exception as exc:
                        draft.speech_failed = True
                        log.warning("Videodaki konuşma çözülemedi (%s)", type(exc).__name__)
            with local_detector() as vision:
                photos = [detect_photo(vision, files.file(p.filename)) for p in draft.photos]
            with SessionLocal() as session:
                anchors = tuple(
                    (prompt, bool(image_path and image_path.strip()))
                    for prompt, image_path in session.execute(
                        select(Anchor.detector_prompt, Anchor.image_path).where(Anchor.room_id == draft.room_id)
                    )
                ) if draft.room_id is not None else ()
                items = tuple(session.execute(
                    select(Item.id, Item.name, Item.detector_prompt, func.count(ItemReference.id))
                    .outerjoin(ItemReference).group_by(Item.id).order_by(Item.id)
                ))
            draft.suggestions = select_suggestions(photos, anchors, items)
            if get_settings().setup_check_active and draft.suggestions:
                _check_suggestions(files, draft)
                use_checked_names(draft.suggestions, anchors)
            if draft.note or draft.speech:
                process_note(files, draft, anchors, items, _check_crop, key_times, speech_frames)
            draft.status = "done"
    except JobTimeoutException:
        draft.status = "failed"
        draft.error = "Oda önerileri hazırlanırken iş süresi doldu."
        raise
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
    finally:
        if draft.status in ("failed", "done"):
            try:
                files.save(draft, update=True)
            except FileNotFoundError:
                pass  # İş sürerken iptal edilen taslak geri gelmesin.

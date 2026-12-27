"""GPU worker işleri. RQ ile çağrılır: app.worker.pipeline.process_observation(id)."""

from __future__ import annotations

import logging
import time
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TypeVar
from zoneinfo import ZoneInfo

import numpy as np
from PIL import ExifTags, Image
from sqlalchemy import select, union_all, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, selectinload

from ..book_candidates import SpineLine
from ..cloud_ai import TokenUsage, vision_available
from ..config import Settings, get_settings
from ..db import SessionLocal
from ..gpulock import gpu_lock, unload_ollama_if_loaded
from ..jobs import setup_barrier
from ..kinds import SURFACE_KINDS, surface_kind
from ..media import mask_local_paths, resolve_media_path, save_evidence_image
from ..models import Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting, Stack
from ..spatial import (
    SAME_OBJECT_IOU, Box, best_anchor, box_iou, count_books, group_stacks, inside_shelf, is_edge_clipped, is_shelf,
    merge_book_regions, neighbors, on_verified_surface, select_anchor_parts, shelf_band_boxes, shelf_level,
    support_chain, surface_undecided, vlm_candidate, x_overlap, y_overlap,
)
from ..textmatch import book_prompt, match_spine_titles, name_key, prompt_list
from ..whereabouts import latest_rooms
from . import spine_ocr
from .matching import assign_greedy, compatible_item_costs, cosine_distance, stack_matches_room
from .photo_search import MATCH_DISTANCE, MAX_CANDIDATES, MAX_ITEMS, isolate, patch_distance
from .twins import resolve_twins
from .video import (
    confirmed_items, consolidate_video_sightings, extract_keyframes, keyframe_options, read_creation_time, sharpness_score,
    take_keyframes, video_twins,
)
from .vision import (
    TV_STAND_PROMPTS, Detection, JobTimeoutException, Vision, crop, find_tv_stand, open_image, resize_for_inference,
    scale_box, second_look, select_reference_box, select_shelf_with_fallback, with_depth, with_tv_stand,
)
from .vlm import (
    SURFACES, ReferenceSearchError, VlmPool, ask_on, ask_surface, book_listing_enabled, clean_book_candidates,
    crop_region, find_missing_items, find_reference, has_vertical_spines, read_book_spines, reference_sample,
    vlm_budget, vlm_budget_exhausted,
)

log = logging.getLogger("visroom.worker")
T = TypeVar("T")
_vision: Vision | None = None

OCR_FRAMES = 3  # videoda raf okuyan kare sayısı, görsel modelle aynı
OCR_SECONDS = 60.0  # bu süreden sonra yeni raf okunmaya başlanmaz
VIDEO_VLM_FRAMES = 2  # konumu belirsiz eşya başına VLM'e sorulan en net kare sayısı
REFERENCE_BATCH_SIZE = 16
REFERENCE_WORKERS = 6
SURFACE_WORKERS = 6
LOCAL_WINDOW = 12  # yerelde kesitleri bellekte tutulan eşya sayısı
LOCAL_SEARCH_SHARE = 0.7  # yerel eşya aramasının süre bütçesindeki payı, bulunanların yerini sormaya da süre kalsın
MOVE_ROOM_CONFIDENCE = 0.50  # referanssız eşyayı başka odaya taşımak için gereken tespit güveni
CLOCK_TOLERANCE = timedelta(minutes=5)  # kamera ile sunucu saati arasındaki kabul edilen fark
OBSERVATION_LOCK_TTL = 960  # sn: RQ iş süresinden (900) uzun, kilit iş bitmeden kendiliğinden düşmesin


def vision() -> Vision:
    global _vision
    if _vision is None:
        _vision = Vision()
    return _vision


def reference_target(v: Vision, image: Image.Image, prompts: list[str], s: Settings) -> tuple[Image.Image, Box]:
    """Gömme ve ölçümde aynı kesiti kullan. Tespiti küçük görüntüde yap, özgün çözünürlükten kes."""
    work_img, scale = resize_for_inference(image, s.max_image_side)
    ref_imgsz = min(640, s.detect_imgsz)
    dets = v.detect(work_img, prompts, imgsz=ref_imgsz)
    if not dets and s.detect_imgsz != ref_imgsz:
        dets = v.detect(work_img, prompts, imgsz=s.detect_imgsz)
    best = select_reference_box(dets, work_img.size)
    if best is not None:
        box = scale_box(best, 1.0 / scale)
        target = crop(image, box)
        if target is not None:
            return target, box
    return image, Box(0, 0, image.width, image.height)


def _reference_exists(session: Session, ref_id: int) -> bool:
    try:
        return session.scalar(select(ItemReference.id).where(ItemReference.id == ref_id)) is not None
    except JobTimeoutException:
        raise
    except Exception:
        return True


def embed_references(reference_ids: list[int], setup_key: int | None = None) -> None:
    """Referans fotoğraflardaki eşyaları en çok 16'lık gruplarla kırp ve gömmelerini kaydet."""
    if not reference_ids:
        return
    s = get_settings()
    failed = 0
    with gpu_lock():
        try:
            with SessionLocal() as session:
                setup_barrier(session, setup_key)
                rows = {
                    ref_id: (image_path, detector_prompt)
                    for ref_id, image_path, detector_prompt in session.execute(
                        select(ItemReference.id, ItemReference.image_path, Item.detector_prompt)
                        .join(Item, Item.id == ItemReference.item_id)
                        .where(ItemReference.id.in_(reference_ids))
                    )
                }
                # Aynı istem kümesini arka arkaya tespit et ki YOLOE metin gömmesi önbellekten gelsin.
                by_classes: dict[tuple[str, ...], list[tuple[int, str, list[str]]]] = defaultdict(list)
                for ref_id in dict.fromkeys(reference_ids):
                    row = rows.get(ref_id)
                    if row is None:  # iş kuyruktayken kayıt silinmiş olabilir
                        log.warning("referans %s bulunamadı, gömme atlandı", ref_id)
                        continue
                    image_path, detector_prompt = row
                    prompts = prompt_list(detector_prompt)
                    by_classes[tuple(sorted(set(prompts)))].append((ref_id, image_path, prompts))
                ordered = [entry for group in by_classes.values() for entry in group]
                if not ordered:
                    return
                v = vision()
                unload_ollama_if_loaded(s.ollama_url)
                for start in range(0, len(ordered), REFERENCE_BATCH_SIZE):
                    batch = ordered[start:start + REFERENCE_BATCH_SIZE]
                    crops: deque[tuple[int, Image.Image, list[float]]] = deque()
                    for ref_id, image_path, prompts in batch:
                        try:
                            image = open_image(image_path)
                            target, box = reference_target(v, image, prompts, s)
                            del image  # tam boy görüntüyü hemen bırak, grupta yalnız kesit kalsın
                            crops.append((ref_id, target, [box.x1, box.y1, box.x2, box.y2]))
                        except JobTimeoutException:
                            raise
                        except Exception:
                            if not _reference_exists(session, ref_id):
                                continue
                            failed += 1
                            log.exception("referans %s gömmesi başarısız", ref_id)
                    v.unload_detector()
                    had_crops = bool(crops)
                    while crops:
                        ref_id, target, bbox = crops.popleft()
                        try:
                            # Tekil çağrı: toplu tensör yuvarlaması sonucu değiştirmesin.
                            embedding = v.embed([target])[0]
                            session.execute(
                                update(ItemReference)
                                .where(ItemReference.id == ref_id)
                                .values(embedding=embedding, bbox=bbox)
                            )
                            session.commit()
                        except JobTimeoutException:
                            session.rollback()
                            raise
                        except Exception:
                            session.rollback()
                            failed += 1
                            log.exception("referans %s gömmesi başarısız", ref_id)
                        finally:
                            del target
                    if had_crops and start + REFERENCE_BATCH_SIZE < len(ordered):
                        v.unload_embedder()
            if failed:
                raise RuntimeError(f"{failed} referans gömmesi başarısız")
        finally:
            if s.unload_models_after_job:
                vision().unload()


def embed_reference(reference_id: int, setup_key: int | None = None) -> None:
    """Referans fotoğraftaki eşyayı kırp ve gömmesini kaydet."""
    embed_references([reference_id], setup_key)


@contextmanager
def _vision_provider(s: Settings, large: bool = False) -> Iterator[bool]:
    """Blok boyunca bütün görsel soruların nereye gideceğini seç, bulut yanıt vermediği için yerele geçildiyse True ver.
    `large`: kullanıcı büyük yerel modeli seçti, bulut hiç denenmez.
    Karar tarama başında bir kez verilir. `Settings` nesnesi ortaktır, RQ her işi ayrı süreçte çalıştırır."""
    previous = s.vlm_provider, s.vlm_model
    fallback = False
    try:
        if large and s.large_model_available:
            s.vlm_provider, s.vlm_model = "ollama", s.vlm_large_model.strip()
        elif s.local_fallback_active and not vision_available(s):
            log.warning("Bulut görsel hizmetine ulaşılamadı, tarama yerel modelle yapılıyor (%s)", s.vlm_model)
            s.vlm_provider, fallback = "ollama", True
        yield fallback
    finally:
        s.vlm_provider, s.vlm_model = previous


def process_observation(observation_id: int, setup_key: int | None = None) -> None:
    s = get_settings()
    with SessionLocal() as session:
        setup_barrier(session, setup_key)
        obs = session.get(Observation, observation_id)
        if obs is None:  # iş kuyruktayken kayıt silinmiş olabilir; kilit almaya ve modelleri yüklemeye gerek yok
            log.warning("gözlem %s bulunamadı, işlem atlandı", observation_id)
            return
        if obs.status == "done":  # kuyruk işi yineledi: ikinci kez kayıt üretme, ham video silinmiş olabilir
            log.warning("gözlem %s zaten işlenmiş, yineleme atlandı", observation_id)
            return
        is_video = obs.source == ObservationSource.video
        created: list[str] = []
        try:
            # Durum kare çıkarma ve GPU bekleyişi boyunca görünür olsun. Yarım kalan iş de buradan yeniden başlar.
            obs.set_status("processing")
            session.commit()
            with _vision_provider(s, obs.large_local_model) as local:
                if obs.local_fallback != local:
                    obs.local_fallback = local
                    session.commit()
                if is_video:
                    # Video çözme CPU ve disk işidir. Kilidi ancak kareler hazır olunca al, /ask boşuna beklemesin.
                    images = _extract_frames(obs, s)
                    seen_at = _capture_time(obs, s)
                    with gpu_lock(timeout=OBSERVATION_LOCK_TTL):
                        _process_video(session, obs, created, images, seen_at)
                else:
                    # Kilit: api'deki /ask (Ollama LLM) ile aynı anda GPU kullanılmasın.
                    with gpu_lock(timeout=OBSERVATION_LOCK_TTL):
                        try:
                            _process_photo(session, obs, created)
                        finally:
                            if s.unload_models_after_job:
                                vision().unload()
            # Konumlar ve son durum birlikte kalıcı olur. Kesilen iş geride kısmi konum bırakmaz.
            obs.set_status("done")
            session.commit()
        except Exception as e:  # iş düşse bile kaydı işaretle
            for path in created:
                try:
                    Path(path).unlink(missing_ok=True)
                except OSError:
                    log.warning("gözlem %s: kanıt dosyası silinemedi", observation_id, exc_info=True)
            try:
                session.rollback()
                # SQL hata metnindeki parametreler kayıtların içeriğini de taşır, hiç yazılmaz.
                obs.set_status(
                    "failed", "Gözlem kaydedilemedi." if isinstance(e, SQLAlchemyError)
                    else mask_local_paths(repr(e), s.media_dir)[:1000]
                )
                session.commit()
            except JobTimeoutException:
                raise
            except Exception:
                log.exception("gözlem %s: hata durumu kaydedilemedi", observation_id)
            raise

        # Başarılı kaydın hata yoluna bir daha girme. Kanıtlar artık kalıcıdır.
        try:
            if is_video and s.video_delete_raw_after_process and obs.image_path:
                _delete_raw_video(session, obs, s.media_dir)
        except JobTimeoutException:
            session.rollback()
            raise
        except Exception:
            log.warning("gözlem %s: ham video temizliği tamamlanamadı", observation_id, exc_info=True)
            session.rollback()


def _delete_raw_video(session: Session, obs: Observation, media_dir: str) -> None:
    path = resolve_media_path(obs.image_path, media_dir)
    if path is None:
        log.warning("gözlem %s: ham video yolu doğrulanamadı", obs.id)
        return
    if any(path.is_relative_to((Path(media_dir) / folder).resolve()) for folder in ("evidence", "references")):
        return

    # Hatalı veya ortak bir yol başka bir kaydın dosyasını silmesin.
    paths = (obs.image_path, str(path))
    shared = union_all(
        select(Sighting.id).where(Sighting.evidence_path.in_(paths)),
        select(ItemReference.id).where(ItemReference.image_path.in_(paths)),
        select(Observation.id).where(Observation.id != obs.id, Observation.image_path.in_(paths)),
    )
    if session.scalar(shared.limit(1)) is not None or resolve_media_path(obs.image_path, media_dir) != path:
        return
    path.unlink(missing_ok=True)
    obs.image_path = None
    session.commit()


def _photo_time(path: str, tz: str) -> datetime | None:
    """Fotoğrafın EXIF çekim zamanı, saat dilimsiz UTC. EXIF yerel saat taşır, `tz` ile çevrilir."""
    with Image.open(path) as image:
        exif = image.getexif()
        capture = exif.get_ifd(ExifTags.IFD.Exif)
    tags = ExifTags.Base
    values = (
        capture.get(tags.DateTimeOriginal), exif.get(tags.DateTimeOriginal),
        capture.get(tags.DateTimeDigitized), exif.get(tags.DateTime),
    )
    for value in values:
        text = value.decode("ascii", errors="ignore") if isinstance(value, bytes) else str(value or "")
        try:
            local = datetime.strptime(text.strip("\x00 "), "%Y:%m:%d %H:%M:%S")
        except ValueError:  # etiket yok ya da "0000:00:00 00:00:00" gibi boş değer
            continue
        return local.replace(tzinfo=ZoneInfo(tz)).astimezone(timezone.utc).replace(tzinfo=None)
    return None


def _capture_time(obs: Observation, s: Settings) -> datetime:
    """Görüntünün gerçek çekim zamanı (saat dilimsiz UTC). Üst veri yoksa gözlemin kayıt zamanı."""
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    captured = None
    if obs.image_path:
        try:
            if obs.source == ObservationSource.video:
                captured = read_creation_time(obs.image_path)
            else:
                captured = _photo_time(obs.image_path, s.timezone)
        except JobTimeoutException:
            raise
        except Exception as exc:
            log.info("gözlem %s: çekim zamanı okunamadı (%s)", obs.id, type(exc).__name__)
    # Kapsayıcının sıfır tarihi (1904, 1970) ve ileri ayarlı kamera saati geçersizdir: gelecekteki bir kayıt
    # sonraki bütün "son görüldü" bilgilerini gölgelerdi.
    if captured is not None and captured.year >= 2000 and captured <= now + CLOCK_TOLERANCE:
        return captured
    created = obs.created_at
    if created is None:
        return now
    return created.astimezone(timezone.utc).replace(tzinfo=None) if created.tzinfo else created


@dataclass
class _Catalog:
    """Gözlemin bütün karelerinde aynı kalan kayıtlar ve tespit istemleri."""
    seen_at: datetime
    anchor_by_id: dict[int, Anchor]
    anchors_by_prompt: dict[str, list[Anchor]]
    stacks: list[Stack]
    stack_rooms: dict[int, int] | None
    books: list[Item]
    prompt_owners: Counter[str]
    main_prompts: list[str]
    support_only: list[str]
    furniture_groups: list[set[str]]
    no_chain: set[str]
    shelf_ids: set[int]
    item_names: dict[int, str]
    item_prompts: dict[int, set[str]]
    refs: dict[int, list[list[float]]]
    reference_items: list[Item]
    photo_items: list[Item]  # yerel olarak fotoğrafıyla aranabilecekler
    no_ref: list[Item]
    no_ref_owners: Counter[str]
    elsewhere: set[int]  # son bilinen yeri başka bir oda olan referanssız eşyalar


@dataclass
class _Frame:
    """Tespit ve geometri işlenmiş görüntüde, kırpmalar ve kayıt kutuları orijinal ölçekte."""
    image: Image.Image
    work_img: Image.Image
    to_orig: float
    dets: list[Detection] = field(default_factory=list)
    depth: np.ndarray | None = None
    anchor_boxes: dict[int, Box] = field(default_factory=dict)
    anchor_conf: dict[int, float] = field(default_factory=dict)
    sightings: list[Sighting] = field(default_factory=list)
    uncertain: list[tuple[Sighting, Box, str]] = field(default_factory=list)
    book_boxes: list[tuple[Box, float]] = field(default_factory=list)
    twin_ids: dict[int, int] = field(default_factory=dict)  # tespit sırası -> aynı istemli iki çapadan hangisi
    undecided: list[Box] = field(default_factory=list)  # hangi ikiz olduğu bilinmeyen mobilya kutuları

    @classmethod
    def prepare(cls, image: Image.Image, max_side: int) -> _Frame:
        work_img, scale = resize_for_inference(image, max_side)
        return cls(image, work_img, 1.0 / scale)


def _shelf_ids(anchor_by_id: dict[int, Anchor]) -> set[int]:
    return {aid for aid, anchor in anchor_by_id.items() if is_shelf(anchor.shelf_levels)}


def _prepare_catalog(session, obs: Observation, s: Settings, seen_at: datetime) -> _Catalog:
    # Sabit sıra: ortak istemli çapa gruplarında kutuyu hangisinin alacağı sorgudan sorguya değişmesin.
    anchors = session.scalars(select(Anchor).where(Anchor.room_id == obs.room_id).order_by(Anchor.id)).all()
    items = session.scalars(select(Item).options(selectinload(Item.references)).order_by(Item.id)).all()
    stacks = session.scalars(select(Stack).options(selectinload(Stack.members)).order_by(Stack.id)).all()
    stack_item_ids = {m.item_id for st in stacks for m in st.members}
    stack_rooms = None
    if stack_item_ids and session.scalar(select(Room.id).offset(1).limit(1)) is not None:
        stack_rooms = latest_rooms(session, stack_item_ids)
    books = [it for it in items if it.id in stack_item_ids or book_prompt(it.detector_prompt)]

    # Zemin ve duvar rafı YOLOE'ye sorulmaz, istemleri diğer tespitleri de değiştirmesin.
    detected = [a for a in anchors if surface_kind(a.detector_prompt) is None]
    # Her çapa/eşya virgülle birden çok istem taşıyabilir ("bottle, plastic bottle").
    anchor_owners = Counter(p for a in detected for p in prompt_list(a.detector_prompt))
    item_owners = Counter(p for it in items for p in prompt_list(it.detector_prompt))
    item_words = set(item_owners)
    if stacks or books:
        item_words.update(("book", "books"))
    prompts = set(anchor_owners) | item_words
    # Çeldiriciler (monitör, lamba) eşyalarla AYNI geçişte: monitör "laptop", lamba "microphone" kutusu olmasın.
    # Kullanıcının çapa/eşya istemiyle çakışanlar çeldirici sayılmaz (o istemin tespiti normal kullanılır).
    extra_distractors = {p for raw in s.distractor_prompts for p in prompt_list(raw)} - prompts
    # Destek zinciri istemleri AYRI geçişte: aynı sözlükte olurlarsa eşyaların tespitini çalarlar
    # (YOLOE her kutuya tek sınıf verir: şişe "bottle" olunca "water bottle" eşyası bulunamaz).
    support_only = sorted(set(s.support_prompts) - prompts - extra_distractors)
    anchors_by_prompt: dict[str, list[Anchor]] = defaultdict(list)
    for a in detected:
        anchors_by_prompt[a.detector_prompt].append(a)
    anchor_by_id = {a.id: a for a in anchors}
    shelf_ids = _shelf_ids(anchor_by_id)
    # Eşya (yığın üyeleri dahil) veya rafla paylaşılan istemlerin ilk kutularını koru.
    shelf_words = {p for a in detected if a.id in shelf_ids for p in prompt_list(a.detector_prompt)}
    furniture_groups = [set(prompt_list(text)) - item_words - shelf_words for text in anchors_by_prompt]
    tracked = sorted((i for i in items if i.id not in stack_item_ids), key=lambda i: i.id)
    item_prompts = {it.id: set(prompt_list(it.detector_prompt)) for it in tracked}
    refs = {it.id: [list(r.embedding) for r in it.references if r.embedding is not None] for it in tracked}
    refs = {item_id: embs for item_id, embs in refs.items() if embs}
    # Katalogda tek kitap olsa bile kutudan hangi kitap olduğu anlaşılamaz.
    book_ids = {it.id for it in books}
    unembedded = [it for it in tracked if it.id not in refs and it.id not in book_ids]
    # Referansı kayıtlı ama gömmesi bekleyen eşya genel kutu eşleştirmesine düşmez: kendi referansıyla tanınmalı.
    no_ref = [it for it in unembedded if not it.references]
    last_rooms = latest_rooms(session, [it.id for it in no_ref]) if no_ref else {}
    with_photo = [it for it in tracked if it.id in refs and it.id not in book_ids]
    photo_items = with_photo if s.photo_search_enabled else []
    if len(photo_items) > MAX_ITEMS:  # sınır dolarsa önce bu odada görülenler aransın
        rooms = latest_rooms(session, [it.id for it in photo_items])
        photo_items = sorted(photo_items, key=lambda it: rooms.get(it.id) != obs.room_id)
    reference_items = sorted(with_photo, key=lambda it: it.id) if s.reference_search_active else []
    if reference_items and s.vlm_provider == "ollama":  # yerelde süre hepsine yetmeyebilir
        rooms = latest_rooms(session, [it.id for it in reference_items])
        reference_items.sort(key=lambda it: rooms.get(it.id) != obs.room_id)
    return _Catalog(
        seen_at=seen_at, stack_rooms=stack_rooms,
        anchor_by_id=anchor_by_id, anchors_by_prompt=anchors_by_prompt, stacks=stacks, books=books,
        prompt_owners=anchor_owners + item_owners, main_prompts=sorted(prompts | extra_distractors),
        support_only=support_only,
        furniture_groups=[group for group in furniture_groups if group],
        no_chain=set(anchor_owners) | extra_distractors, shelf_ids=shelf_ids,
        item_names={it.id: it.name for it in items}, item_prompts=item_prompts, refs=refs,
        reference_items=reference_items, photo_items=photo_items,
        no_ref=no_ref, elsewhere={item_id for item_id, room_id in last_rooms.items() if room_id != obs.room_id},
        # Yine de istemin ortağıdır: gördüğümüz "bottle" onunki de olabilir, tek referanssız eşyaya verilmemeli.
        no_ref_owners=Counter(p for it in unembedded for p in item_prompts[it.id]),
    )


def _detect_frame(v: Vision, frame: _Frame, catalog: _Catalog) -> None:
    dets = v.detect(frame.work_img, catalog.main_prompts)
    if catalog.support_only:
        dets += v.detect(frame.work_img, catalog.support_only)
    if catalog.furniture_groups:
        dets = second_look(v, frame.work_img, dets, catalog.furniture_groups)

    # Yakın çekim yedeğini derinlik modelini yüklemeden, YOLOE hâlâ bellekteyken dene.
    for prompt, group in catalog.anchors_by_prompt.items():
        if len(group) != 1 or group[0].id not in catalog.shelf_ids:
            continue
        shelf_prompts = prompt_list(prompt)
        parts = [d for d in dets if d.prompt in shelf_prompts]
        if not parts:
            continue
        _, alt = select_shelf_with_fallback(v, frame.work_img, shelf_prompts, parts, depth=None)
        if alt:
            # Ortak istemde diğer çapa veya eşyanın adaylarını koru.
            if all(catalog.prompt_owners[p] == 1 for p in shelf_prompts):
                dets = [d for d in dets if d.prompt not in shelf_prompts]
            dets.extend(alt)

    # TV ünitesi yalnızca odada kayıtlıysa aranır. İkinci bir ünitede televizyonun hangisinde durduğu bilinemez.
    stands = [p for p in catalog.anchors_by_prompt if TV_STAND_PROMPTS.intersection(prompt_list(p))]
    if len(stands) == 1 and len(catalog.anchors_by_prompt[stands[0]]) == 1:
        own = prompt_list(stands[0])
        # Eşyayla ortak istemin tespitlerine dokunma, yalnızca başka çapalara ait adlar ünitenin rakibidir.
        others = {
            p for text in catalog.anchors_by_prompt if text != stands[0] for p in prompt_list(text)
        } - set().union(*catalog.item_prompts.values()) - set(own)
        dets = with_tv_stand(dets, find_tv_stand(v, frame.work_img, own[0]), set(own), others)
    frame.dets = dets


def _supplement(v: Vision, frames: list[_Frame], catalog: _Catalog) -> None:
    """İsteğe bağlı H2+ takviyesi. Bozuk ağırlık veya çalışma hatası gözlemi düşürmesin."""
    try:
        v.supplement_weak_frames([(f.work_img, catalog.main_prompts, f.dets) for f in frames])
    except JobTimeoutException:
        raise
    except Exception as exc:
        log.warning("H2+ takviyesi başarısız oldu, taban tespitlerle devam ediliyor (%s)", exc)


def _resolve_twins(frames: list[_Frame], catalog: _Catalog, s: Settings) -> None:
    """Aynı istemli iki mobilyayı saklanan karelerinden ayırt et. İkiz yoksa hiçbir istek yapılmaz."""
    if any(len(group) == 2 for group in catalog.anchors_by_prompt.values()):
        decisions = resolve_twins([(f.work_img, f.dets) for f in frames], catalog.anchors_by_prompt, s)
        if s.vlm_provider == "ollama":
            unload_ollama_if_loaded(s.ollama_url)  # sıradaki derinlik modeli yerel modelle birlikte sığmaz
        for frame, ids in zip(frames, decisions, strict=True):
            frame.twin_ids = ids


def _drop_near_undecided(frame: _Frame) -> None:
    """Belirsiz yatağın üstündeki eşyayı öteki yatağın "yanında" diye yazma. Konumu belirsiz kalır, kaydedilmez."""
    for sg in frame.sightings if frame.undecided else ():
        if sg.bbox is None or sg.relation is None or sg.relation in (Relation.on, Relation.inside):
            continue
        box = scale_box(Box(*sg.bbox), 1.0 / frame.to_orig)
        x, y = (box.x1 + box.x2) / 2, (box.y1 + box.y2) / 2
        if any(b.x1 <= x <= b.x2 and b.y1 <= y <= b.y2 for b in frame.undecided):
            sg.relation = sg.anchor_id = None


def _embed_boxes(v: Vision, image: Image.Image, boxes: dict[int, Box], to_orig: float) -> dict[int, list[float]]:
    """Kutuları orijinal görüntüden kırpıp tek çağrıda göm. Görüntü dışında kalan boş kutuları atla."""
    crops = {i: crop(image, scale_box(box, to_orig)) for i, box in boxes.items()}
    valid = {i: piece for i, piece in crops.items() if piece is not None}
    return dict(zip(valid, v.embed(list(valid.values())))) if valid else {}


def _match_frame(v: Vision, frame: _Frame, catalog: _Catalog, obs: Observation, threshold: float) -> None:
    """Fotoğraf ve video için aynı çapa, destek zinciri, eşya ve yığın kurallarını uygula."""
    image, to_orig, dets, depth = frame.image, frame.to_orig, frame.dets, frame.depth
    boxes = [with_depth(d.box, depth) for d in dets]
    location = dict(depth=depth, to_orig=to_orig, img_h=frame.work_img.height, seen_at=catalog.seen_at)

    def same_object(det_idx: int) -> set[int]:
        """Aynı fiziksel nesneyi gösteren diğer tespitler (iki istem, iki kutu)."""
        box = dets[det_idx].box
        return {j for j, d in enumerate(dets) if j != det_idx and box_iou(box, d.box) >= SAME_OBJECT_IOU}

    # 1) Çapaları bul. Aynı sınıftan birden çok çapa varsa gömme ile ayırt et.
    by_prompt: dict[str, list[int]] = defaultdict(list)
    for idx, d in enumerate(dets):
        by_prompt[d.prompt].append(idx)

    anchor_boxes, anchor_conf = frame.anchor_boxes, frame.anchor_conf
    used: set[int] = set()

    def candidates(prompt_text: str) -> list[int]:
        """Bir istem metninin (eşanlamlılarıyla) tespitleri, güvene göre azalan. Başka bir çapanın kutusu (veya
        aynı mobilyanın ikinci kutusu) aday değildir: "desk, table" ile "coffee table, table" tek masayı paylaşmasın."""
        idx = {i for p in prompt_list(prompt_text) for i in by_prompt.get(p, [])} - used
        taken = [*anchor_boxes.values(), *(dets[i].box for i in used)]
        free = [i for i in idx if all(box_iou(dets[i].box, box) < SAME_OBJECT_IOU for box in taken)]
        return sorted(free, key=lambda i: (-dets[i].conf, i))

    for prompt, group in catalog.anchors_by_prompt.items():
        cand = candidates(prompt)
        if not cand:
            continue
        if len(group) == 1:
            # Tek çapa: örtüşen parçalarını birleştir (YOLOE büyük masayı parça parça verebilir).
            # Yalnızca gerçekten birleşen parçalar "kullanıldı" sayılır: örtüşüp düzlem şartından kalanlar
            # (masanın arkasıyla sehpayı kapsayan tespit) başka bir eşyaya/çapaya aday kalır.
            main, merged, taken = select_anchor_parts(
                boxes, {i: dets[i].conf for i in cand}, depth, shelf=group[0].id in catalog.shelf_ids,
            )
            if taken:
                boxes[main] = with_depth(merged, depth)
                used.update(taken)
            pairs = {group[0].id: main}
        elif any(a.embedding is None for a in group) and any(i in frame.twin_ids for i in cand):
            pairs = {}
            for i in cand:  # güveni yüksek olan önce
                if i in frame.twin_ids:
                    pairs.setdefault(frame.twin_ids[i], i)
        elif any(a.embedding is None for a in group):
            frame.undecided.extend(boxes[i] for i in cand)
            log.warning(
                "gözlem %s: %s çapaları aynı istemi (%s) paylaşıyor ve görünümleriyle ayırt edilemiyor, atlandı",
                obs.id, ", ".join(a.name for a in group), prompt,
            )
            continue
        else:
            embs = _embed_boxes(v, image, {i: boxes[i] for i in cand}, to_orig)
            costs = {(a.id, i): cosine_distance(list(a.embedding), emb) for a in group for i, emb in embs.items()}
            pairs = assign_greedy(costs, max_cost=1.0, conflicts={i: same_object(i) for i in embs})
        for anchor_id, det_idx in pairs.items():
            anchor_boxes[anchor_id] = boxes[det_idx]
            anchor_conf[anchor_id] = dets[det_idx].conf
            used.add(det_idx)
        if len(group) > 1 and frame.twin_ids:
            frame.undecided.extend(boxes[i] for i in cand if i not in frame.twin_ids)
    anchor_by_id = catalog.anchor_by_id

    # 1b) Destek zinciri: masanın üstündeki her şey (klavye, kitap, eşyalar) masanın destek bölgesine eklenir.
    #     Kitaplıkta yapılmaz: raftaki kitaplar "içinde"dir, inside_shelf ele alır.
    #     Çapa sınıfındaki fazladan tespitler (ör. sehpanın "desk" diye ikinci tespiti) ve çeldiriciler
    #     (duvara asılı monitör, lamba) zincire girmez.
    others = [boxes[i] for i, d in enumerate(dets) if d.prompt not in catalog.no_chain]
    for aid, abox in list(anchor_boxes.items()):
        if abox.mask is not None and aid not in catalog.shelf_ids:
            anchor_boxes[aid] = replace(abox, support=support_chain(abox, others, depth))

    # 2) Eşyaları bul (yığın üyesi kitaplar hariç, onlar 3. adımda).
    sightings, uncertain = frame.sightings, frame.uncertain
    item_prompts, refs = catalog.item_prompts, catalog.refs

    def add_sighting(item_id: int, det_idx: int, confidence: float, **detail) -> None:
        used.update({det_idx}, same_object(det_idx))
        sg = _locate(item_id, obs, boxes[det_idx], anchor_boxes, anchor_by_id, confidence, **location)
        sg.detail = {**sg.detail, **detail}
        sightings.append(sg)
        uncertain.append((sg, boxes[det_idx], dets[det_idx].prompt))

    # 2a) Referans fotoğrafı olanlar tek havuzda yarışır: ortak istemli ("bottle") tespiti, sırası önce gelen
    #     değil, referansı en yakın olan eşya alır.
    ref_prompts = {p for item_id in refs for p in item_prompts[item_id]}
    cand = [i for i, d in enumerate(dets) if i not in used and d.prompt in ref_prompts]
    if cand:
        embs = _embed_boxes(v, image, {i: boxes[i] for i in cand}, to_orig)
        costs = compatible_item_costs(embs, {i: dets[i].prompt for i in embs}, refs, item_prompts)
        conflicts = {i: same_object(i) for i in embs}
        for item_id, det_idx in assign_greedy(costs, threshold, conflicts).items():
            cost = costs[(item_id, det_idx)]
            add_sighting(item_id, det_idx, max(0.0, 1.0 - cost), match_distance=round(cost, 4))

    # 2b) Referansı olmayanlar kalan tespitlerden en güvenlisini alır; yalnızca başka bir referanssız eşyayla
    #     paylaşılmayan istemlerde (paylaşılanda hangisi olduğu bilinemez, rastgele atanmaz). Aynı nesnenin iki
    #     kutusu iki eşyaya aday olursa kayıt sırası değil, daha güvenli tespit kazanır.
    costs = {}
    for it in catalog.no_ref:
        cand = [i for i, d in enumerate(dets) if i not in used and d.prompt in item_prompts[it.id]]
        unique = [i for i in cand if catalog.no_ref_owners[dets[i].prompt] == 1]
        # Türü tutan herhangi bir nesne aday olur. Başka odada bilinen eşyayı zayıf bir benzerlik buraya taşımasın.
        floor = MOVE_ROOM_CONFIDENCE if it.id in catalog.elsewhere else 0.0
        costs.update({(it.id, i): 1.0 - dets[i].conf for i in unique if dets[i].conf >= floor})
        if cand and not unique:
            log.warning(
                "gözlem %s: eşya %s atlandı, istemi (%s) referanssız başka bir eşyayla ortak; referans fotoğrafı ekleyin",
                obs.id, it.id, ", ".join(sorted({dets[i].prompt for i in cand})),
            )
    conflicts = {i: same_object(i) for _, i in costs}
    for item_id, det_idx in assign_greedy(costs, 1.0, conflicts).items():
        add_sighting(item_id, det_idx, dets[det_idx].conf * 0.7)

    # 3) Kitap yığınları: yalnızca kitap sayısı bire bir tutan tek yığın ve tek kayıt varsa eşle. Tek kitap yığın
    #    değildir; aynı boyda ikinci bir yığında hangisi olduğu bilinemez. Kalanları sırt okuma tanır.
    book_idx = [i for i in by_prompt.get("book", []) if i not in used]
    groups = [[book_idx[j] for j in g] for g in group_stacks([boxes[i] for i in book_idx])]
    stack_sizes = Counter(len(st.members) for st in catalog.stacks)
    for st in catalog.stacks:
        size = len(st.members)
        matches = [g for g in groups if len(g) == size]
        if size < 2 or not matches:
            continue  # emin değiliz, kaydetme
        if stack_sizes[size] > 1 or len(matches) > 1:
            log.warning("gözlem %s: yığın %s atlandı, %d kitaplık birden çok yığın var", obs.id, st.id, size)
            continue
        if not stack_matches_room([m.item_id for m in st.members], obs.room_id, catalog.stack_rooms):
            log.warning(
                "gözlem %s: yığın %s sayıyla eşleştirilmedi, üyelerin çoğunluğu son olarak bu odada görülmedi",
                obs.id, st.id,
            )
            continue
        for member, det_idx in zip(st.members, matches[0]):  # ikisi de üstten alta sıralı
            sg = _locate(
                member.item_id, obs, boxes[det_idx], anchor_boxes, anchor_by_id, dets[det_idx].conf, **location,
            )
            sg.stack_id = st.id
            sg.detail = {**sg.detail, "stack_position": member.position, "stack_size": size}
            sightings.append(sg)

    frame.book_boxes = [(boxes[i], d.conf) for i, d in enumerate(dets) if d.prompt in ("book", "books")]


def _missing_books(frame: _Frame, catalog: _Catalog) -> list[tuple[int, list[str]]]:
    known = {sg.item_id for sg in frame.sightings if sg.relation is not None}
    return [(it.id, [it.name, *it.aliases]) for it in catalog.books if it.id not in known]


def _read_frame_books(
    frame: _Frame, obs: Observation, catalog: _Catalog, missing: list[tuple[int, list[str]]],
    lines: list[SpineLine] | None,
) -> None:
    frame.sightings.extend(_read_book_spines(
        frame.image, frame.work_img, obs, missing, catalog.stacks, frame.book_boxes, frame.anchor_boxes,
        catalog.anchor_by_id, frame.anchor_conf, frame.depth, frame.to_orig, catalog.seen_at, lines,
    ))


def _open_references(item: Item, media_dir: str, prepare: Callable[[Image.Image, Box], T | None]) -> list[T]:
    """Kutusu kayıtlı referanslardan örnek al. Eski veya bozuk kayıtta tam fotoğrafa dönme."""
    ready = []
    for ref in item.references:
        if not ref.bbox:
            log.info("Referans %s için kutu yok, aramada atlandı", ref.id)
        else:
            ready.append(ref)
    prepared = []
    for ref in reference_sample(sorted(ready, key=lambda r: r.id)):
        try:
            path = resolve_media_path(ref.image_path, media_dir)
            if path is None or not isinstance(ref.bbox, list) or len(ref.bbox) != 4:
                raise ValueError
            with open_image(path) as image:
                result = prepare(image, Box(*ref.bbox))
            if result is not None:
                prepared.append(result)
        except JobTimeoutException:
            raise
        except Exception as exc:
            log.warning("Referans %s kesilemedi (%s)", ref.id, type(exc).__name__)
    return prepared


def _reference_crops(item: Item, media_dir: str) -> list[Image.Image]:
    """Buluta yalnızca kayıtlı kutu gider."""
    return _open_references(item, media_dir, crop)


def _reference_photos(item: Item, s: Settings) -> list[tuple[Image.Image, Box]]:
    """Görsel istem kutunun çevresini de görmeli, fotoğrafı yalnızca küçült."""
    def shrink(image: Image.Image, box: Box) -> tuple[Image.Image, Box]:
        small, scale = resize_for_inference(image, s.max_image_side)
        return (small.copy() if small is image else small), scale_box(box, scale)

    return _open_references(item, s.media_dir, shrink)


def _photo_candidates(v: Vision, frame: _Frame) -> list[tuple[int, Box, np.ndarray | None, Image.Image]]:
    """Karede başka eşyaya veya mobilyaya verilmemiş adaylar. Tam boy maskeleri sıkıştırarak tut."""
    known = [scale_box(Box(*sg.bbox), 1.0 / frame.to_orig) for sg in frame.sightings if sg.bbox]
    known.extend(frame.anchor_boxes.values())
    by_item: dict[int, list[Detection]] = defaultdict(list)
    for det in v.detect_references(frame.work_img):
        if all(box_iou(det.box, box) < SAME_OBJECT_IOU for box in known):
            by_item[int(det.prompt)].append(det)
    candidates = []
    for item_id, dets in sorted(by_item.items()):
        for det in sorted(dets, key=lambda d: -d.conf)[:MAX_CANDIDATES]:
            if (piece := isolate(frame.work_img, det.box)) is not None:
                mask = None if det.box.mask is None else np.packbits(det.box.mask)
                candidates.append((item_id, replace(det.box, mask=None), mask, piece))
    return candidates


def _search_by_photo(v: Vision, frames: list[_Frame], obs: Observation, catalog: _Catalog, s: Settings) -> None:
    """Hiçbir karede bulunamayan eşyaları referans fotoğraflarıyla ara. Bulunmuş eşyaya dokunma.
    Kelimenin tutmadığı veya tek vektörlük gömmenin açı değişince tanımadığı eşya burada yakalanır."""
    seen = {sg.item_id for frame in frames for sg in frame.sightings}
    missing = [it for it in catalog.photo_items if it.id not in seen][:MAX_ITEMS]
    references = {it.id: photos for it in missing if (photos := _reference_photos(it, s))}
    if not references:
        return
    v.unload_embedder()
    pieces = v.learn_references(references)
    if not pieces:
        return
    found = [_photo_candidates(v, frame) for frame in frames]
    v.unload_detector()
    own = [(item_id, piece) for item_id, group in pieces.items() for piece in group]
    features = v.object_features([piece for _, piece in own] + [c[3] for group in found for c in group])
    known: dict[int, list[np.ndarray]] = defaultdict(list)
    for (item_id, _), rows in zip(own, features):
        known[item_id].append(rows)
    remaining = iter(features[len(own):])
    prompts = {it.id: prompt_list(it.detector_prompt)[0] for it in missing}
    for frame, group in zip(frames, found, strict=True):
        boxes = [box for _, box, _, _ in group]
        costs = {
            (item_id, i): min(patch_distance(ref, rows) for ref in known[item_id])
            for i, ((item_id, *_), rows) in enumerate(zip(group, remaining))
        }
        conflicts = {
            i: {j for j, other in enumerate(boxes) if j != i and box_iou(box, other) >= SAME_OBJECT_IOU}
            for i, box in enumerate(boxes)
        }
        for item_id, i in assign_greedy(costs, MATCH_DISTANCE, conflicts).items():
            _, box, mask, _ = group[i]
            if mask is not None:
                shape = frame.work_img.height, frame.work_img.width
                box = replace(box, mask=np.unpackbits(mask, count=shape[0] * shape[1]).reshape(shape).astype(bool))
            box, cost = with_depth(box, frame.depth), costs[item_id, i]
            sg = _locate(
                item_id, obs, box, frame.anchor_boxes, catalog.anchor_by_id, 1.0 - cost, frame.depth, frame.to_orig,
                img_h=frame.work_img.height, seen_at=catalog.seen_at,
            )
            sg.detail = {**sg.detail, "source": "photo", "match_distance": round(cost, 4)}
            frame.sightings.append(sg)
            frame.uncertain.append((sg, box, prompts[item_id]))


def _try_photo_search(v: Vision, frames: list[_Frame], obs: Observation, catalog: _Catalog, s: Settings) -> None:
    """İsteğe bağlı adımın hatası, bulunmuş konumları kaybettirmesin."""
    try:
        _search_by_photo(v, frames, obs, catalog, s)
    except JobTimeoutException:
        raise
    except Exception as exc:
        log.warning("gözlem %s: fotoğrafla arama tamamlanamadı (%s)", obs.id, type(exc).__name__, exc_info=True)


def _search_frames(
    images: list[Image.Image], prompt: str, refs: list[Image.Image], start: int, stop: int,
) -> tuple[int, Box] | None:
    """Yalnızca görüntüler ve istemle çalış. İlk adayda örtüşme kararını ana iş parçacığına bırak."""
    for index in range(start, min(stop, len(images))):
        if vlm_budget_exhausted():
            break
        original = find_reference(images[index], prompt, refs)
        if original is not None:
            return index, original
    return None


def _find_references(
    frames: list[_Frame], obs: Observation, catalog: _Catalog, s: Settings,
    sharpness: Callable[[_Frame], float] | None = None,
) -> None:
    """Tüm karelerde kayıp olan her eşyayı, çapa görünen en net karelerden başlayarak ara."""
    seen = {sg.item_id for frame in frames for sg in frame.sightings}
    candidates = [it for it in catalog.reference_items if it.id not in seen]
    eligible = [frame for frame in frames if frame.anchor_boxes]
    if not candidates or not eligible or vlm_budget_exhausted():
        return
    if sharpness is not None:
        if s.video_max_missing_vlm_frames <= 0:
            return
        eligible.sort(key=sharpness, reverse=True)
        eligible = eligible[:s.video_max_missing_vlm_frames]
    images = [frame.image for frame in eligible]
    remaining = iter(candidates)
    pending = deque()
    # Yerel model tek istek işler: önce her eşyaya en net karede bak, bulunamayanlara sonraki karede dön.
    local = s.vlm_provider == "ollama"
    workers, window, step = (1, LOCAL_WINDOW, 1) if local else (REFERENCE_WORKERS, REFERENCE_WORKERS, len(images))
    budget = vlm_budget(s.vlm_budget_seconds * LOCAL_SEARCH_SHARE) if local else nullcontext()
    with budget, VlmPool(workers) as pool:
        while True:
            # Kesitleri oturumun sahibi hazırlar. Bellekte en çok `window` eşyanın kesitlerini tut.
            while len(pending) < window and not vlm_budget_exhausted():
                item = next(remaining, None)
                if item is None:
                    break
                prompts = prompt_list(item.detector_prompt)
                if prompts and (refs := _reference_crops(item, s.media_dir)):
                    future = pool.submit(_search_frames, images, prompts[0], refs, 0, step)
                    pending.append((item.id, prompts[0], refs, step, future))
            if not pending:
                return
            item_id, prompt, refs, stop, future = pending.popleft()
            try:
                match = pool.result(future)
            except ReferenceSearchError as exc:
                match = None
                if not vlm_budget_exhausted():
                    log.warning("Gözlem %s, eşya %s atlandı (%s)", obs.id, item_id, exc)
            if match is None:
                if stop < len(images) and not vlm_budget_exhausted():
                    future = pool.submit(_search_frames, images, prompt, refs, stop, stop + step)
                    pending.append((item_id, prompt, refs, stop + step, future))
                continue
            index, original = match
            frame = eligible[index]
            # Tespitler özgün, çapalar çalışma boyutunda. Küçük kimlikli eşya önce kutusunu tüketir.
            box = scale_box(original, 1.0 / frame.to_orig)
            if (any(sg.bbox and box_iou(original, Box(*sg.bbox)) >= SAME_OBJECT_IOU for sg in frame.sightings)
                    or any(box_iou(box, anchor) >= SAME_OBJECT_IOU for anchor in frame.anchor_boxes.values())):
                if index + 1 < len(images) and not vlm_budget_exhausted():
                    stop = index + 1 + step
                    future = pool.submit(_search_frames, images, prompt, refs, index + 1, stop)
                    pending.appendleft((item_id, prompt, refs, stop, future))
                continue
            box = with_depth(box, frame.depth)
            sg = _locate(
                item_id, obs, box, frame.anchor_boxes, catalog.anchor_by_id, 0.70, frame.depth, frame.to_orig,
                img_h=frame.work_img.height, seen_at=catalog.seen_at,
            )
            sg.detail = {**sg.detail, "source": "vlm_reference"}
            frame.sightings.append(sg)
            frame.uncertain.append((sg, box, prompt))


def _missing_items(
    frame: _Frame, catalog: _Catalog, located: set[int] | frozenset[int] = frozenset(),
) -> list[tuple[Item, str]]:
    """Konumu belirsiz olsa bile bu karede tespit edilmiş eşyayı tekrar sorma.
    `located`: konumu videonun başka bir karesinde bulunmuş eşyalar."""
    seen = {sg.item_id for sg in frame.sightings} | located
    missing = []
    for it in catalog.no_ref:
        # Tür eşleşmesi, başka odada görülen referanssız eşyanın taşındığını kanıtlamaz.
        if it.id in seen or it.id in catalog.elsewhere:
            continue
        prompts = catalog.item_prompts[it.id]
        if prompts and all(catalog.no_ref_owners[p] == 1 for p in prompts):
            missing.append((it, prompt_list(it.detector_prompt)[0]))
    return missing


def _missing_item_anchors(frame: _Frame, catalog: _Catalog) -> dict[str, int]:
    """Karede tek bir raf dışı çapayı belirten birincil istemleri seç. Odada aynı istemli ikinci bir çapa varsa bu
    karede bulunmasa bile etiket belirsizdir: görünen masa öteki olabilir."""
    by_label = defaultdict(list)
    for aid, anchor in catalog.anchor_by_id.items():
        if aid not in catalog.shelf_ids and (labels := prompt_list(anchor.detector_prompt)):
            by_label[labels[0]].append(aid)
    return {label: ids[0] for label, ids in by_label.items() if len(ids) == 1 and ids[0] in frame.anchor_boxes}


def _find_frame_missing_items(
    frame: _Frame, obs: Observation, catalog: _Catalog, located: set[int] | frozenset[int] = frozenset(),
) -> None:
    anchors = _missing_item_anchors(frame, catalog)
    items = {label: it.id for it, label in _missing_items(frame, catalog, located)}
    if not anchors or not items or vlm_budget_exhausted():
        return
    matches = find_missing_items(frame.work_img, list(items), list(anchors))
    for item, anchor in matches.items():
        frame.sightings.append(Sighting(
            item_id=items[item], observation_id=obs.id, anchor_id=anchors[anchor], relation=Relation.on,
            detail={"source": "vlm_missing"}, bbox=None, confidence=0.65, seen_at=catalog.seen_at,
        ))


def _save_evidence(
    sg: Sighting, frame: _Frame, catalog: _Catalog, media_dir: str, created: list[str] | None,
) -> None:
    """Yalnızca seçilen kaydı çiz. Çizim hatası doğrulanmış konumu kaybettirmesin."""
    try:
        anchor = frame.anchor_boxes.get(sg.anchor_id)
        anchor_bbox = None
        if anchor is not None:
            box = scale_box(anchor, frame.to_orig)
            anchor_bbox = [box.x1, box.y1, box.x2, box.y2]
        path = save_evidence_image(
            frame.image, sg.bbox, media_dir=media_dir, obs_id=sg.observation_id, item_id=sg.item_id,
            anchor_bbox=anchor_bbox, label=catalog.item_names[sg.item_id],
        )
        if created is not None:
            created.append(path)
        sg.evidence_path = path
    except JobTimeoutException:
        raise
    except Exception:
        log.warning("gözlem %s: eşya %s için kanıt kaydedilemedi", sg.observation_id, sg.item_id, exc_info=True)


def _process_photo(session, obs: Observation, created: list[str] | None = None) -> None:
    """Tek fotoğrafı GPU kilidi altında işle."""
    s = get_settings()
    v = vision()
    frame = _Frame.prepare(open_image(obs.image_path), s.max_image_side)
    catalog = _prepare_catalog(session, obs, s, _capture_time(obs, s))
    unload_ollama_if_loaded(s.ollama_url)
    _detect_frame(v, frame, catalog)
    v.unload_detector()
    if s.specialists_enabled:
        _supplement(v, [frame], catalog)
    _resolve_twins([frame], catalog, s)
    dets = frame.dets
    log.warning(
        "gözlem %s: %d tespit: %s", obs.id, len(dets),
        ", ".join(f"{d.prompt}({d.conf:.2f})@{[round(c) for c in (d.box.x1, d.box.y1, d.box.x2, d.box.y2)]}" for d in dets),
    )
    frame.depth = v.depth_map(frame.work_img) if dets else None
    v.unload_depth()
    _match_frame(v, frame, catalog, obs, s.match_threshold)
    _try_photo_search(v, [frame], obs, catalog, s)

    # İki arama da konum doğrulamasından bağımsız açılabilir.
    collect = book_listing_enabled(s) and not catalog.shelf_ids.isdisjoint(frame.anchor_boxes)
    check_locations = s.vlm_enabled and bool(frame.uncertain or catalog.books)
    # Yerdeki çantanın yakın çekiminde hiçbir mobilya görünmeyebilir.
    check_surfaces = s.surface_check_active and obs.room_id is not None and bool(_weak_entries(frame))
    if check_surfaces or frame.anchor_boxes and (
        collect or check_locations or catalog.reference_items
        or (s.vlm_missing_items_enabled and _missing_items(frame, catalog))
    ):
        v.unload()
        lines: list[SpineLine] | None = [] if collect else None
        with vlm_budget(s.vlm_budget_seconds):
            if catalog.reference_items:
                _find_references([frame], obs, catalog, s)
            if s.vlm_enabled:
                _ask_vlm(frame.work_img, frame.uncertain, frame.anchor_boxes, catalog.anchor_by_id, frame.depth)
                _ask_surfaces(session, [frame], obs, catalog, s)
                missing = _missing_books(frame, catalog) if frame.anchor_boxes else []
                if missing or collect:
                    _read_frame_books(frame, obs, catalog, missing, lines)
            if s.vlm_missing_items_enabled:
                _find_frame_missing_items(frame, obs, catalog)
            if lines:
                obs.book_candidates = clean_book_candidates(lines, catalog.seen_at)
    _try_shelf_ocr([frame], obs, catalog, s)
    _drop_near_undecided(frame)
    # Konumu bulunamayan tespitler kaydedilmez: "son görüldü" bilgisini "konumu belirsiz" ile ezerlerdi.
    # (CLAUDE.md: yanlış konum, hiç konum olmamasından kötü; belirsiz kayıt da önceki doğru konumu gölgeler.)
    sightings = frame.sightings
    located = [sg for sg in sightings if sg.relation is not None]
    if len(located) < len(sightings):
        log.warning("gözlem %s: konumu belirsiz %d tespit kaydedilmedi", obs.id, len(sightings) - len(located))
    for sg in located:
        _save_evidence(sg, frame, catalog, s.media_dir, created)
    session.add_all(located)


# Tek fotoğraf işleyen eski çağrılar için aynı giriş noktasını koru.
_process = _process_photo


def _book_coverage(frame: _Frame, catalog: _Catalog) -> int:
    """Kitaplık ve kitap kutularının kapladığı alanı örtüşen pikselleri bir kez sayarak ölç."""
    regions = [box for aid, box in frame.anchor_boxes.items() if aid in catalog.shelf_ids]
    regions.extend(box for box, _ in frame.book_boxes)
    if not regions:
        return 0
    covered = np.zeros((frame.work_img.height, frame.work_img.width), dtype=bool)
    for box in regions:
        covered[max(0, round(box.y1)):round(box.y2), max(0, round(box.x1)):round(box.x2)] = True
    return int(np.count_nonzero(covered))


def _ask_video_locations(
    frames: list[_Frame], catalog: _Catalog, confirmed: set[int], sharpness: Callable[[_Frame], float],
) -> None:
    """Geometri oylamasının kesinleştiremediği eşyaları, VLM adayı oldukları en net karelerde sor."""
    pending: dict[int, list[tuple[_Frame, tuple[Sighting, Box, str]]]] = defaultdict(list)
    for frame in frames:
        for entry in frame.uncertain:
            sg, box, _ = entry
            if sg.item_id in confirmed or sg.relation in (Relation.on, Relation.inside):
                continue
            if _vlm_anchor(box, frame.anchor_boxes, catalog.anchor_by_id) is not None:
                pending[sg.item_id].append((frame, entry))

    selected: dict[int, list[tuple[Sighting, Box, str]]] = defaultdict(list)
    for candidates in pending.values():
        candidates.sort(key=lambda c: sharpness(c[0]), reverse=True)
        for frame, entry in candidates[:VIDEO_VLM_FRAMES]:
            selected[id(frame)].append(entry)
        # Sorulmayan karelerdeki zayıf "altında" ve "yanında" kararları VLM'in yanıtını oyla bastırmasın.
        for _, (sg, _, _) in candidates[VIDEO_VLM_FRAMES:]:
            _clear_location(sg)
    for frame in frames:
        if entries := selected.get(id(frame)):
            _ask_vlm(frame.work_img, entries, frame.anchor_boxes, catalog.anchor_by_id, frame.depth)


def _video_vlm(session: Session, frames: list[_Frame], obs: Observation, catalog: _Catalog) -> None:
    """Referansla bulunanlar da konum doğrulamasına ve kare oylamasına katılır."""
    s = get_settings()
    scores: dict[int, float] = {}

    def sharpness(frame: _Frame) -> float:
        if id(frame) not in scores:
            scores[id(frame)] = sharpness_score(frame.image)
        return scores[id(frame)]

    if catalog.reference_items:
        _find_references(frames, obs, catalog, s, sharpness)
    lines: list[SpineLine] | None = [] if book_listing_enabled(s) else None
    if s.vlm_enabled:
        confirmed = confirmed_items([frame.sightings for frame in frames])
        _ask_video_locations(frames, catalog, confirmed, sharpness)
        _ask_surfaces(session, frames, obs, catalog, s, sharpness)
        candidates = []
        for frame in frames:
            if not frame.anchor_boxes:
                continue
            missing = _missing_books(frame, catalog)
            if all(item_id in confirmed for item_id, _ in missing):
                if lines is None or catalog.shelf_ids.isdisjoint(frame.anchor_boxes):
                    continue
                missing = []  # kesinleşen kitaplara yeni oy veya masa yığını okuması ekleme
            if area := _book_coverage(frame, catalog):
                candidates.append((area, sharpness(frame), frame, missing))
        candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
        for _, _, frame, missing in candidates[:3]:
            _read_frame_books(frame, obs, catalog, missing, lines)

    if s.vlm_missing_items_enabled and s.video_max_missing_vlm_frames > 0:
        located = {sg.item_id for frame in frames for sg in frame.sightings if sg.relation is not None}
        eligible = [
            frame for frame in frames
            if _missing_item_anchors(frame, catalog) and _missing_items(frame, catalog, located)
        ]
        eligible.sort(key=sharpness, reverse=True)
        for frame in eligible[:s.video_max_missing_vlm_frames]:
            _find_frame_missing_items(frame, obs, catalog, located)
    if lines:
        obs.book_candidates = clean_book_candidates(lines, catalog.seen_at)


def _extract_frames(obs: Observation, s: Settings) -> list[Image.Image]:
    options = keyframe_options(s)
    images = take_keyframes(obs.image_path, options) or extract_keyframes(obs.image_path, **options)
    if not images:
        raise RuntimeError("videodan okunabilir kare çıkarılamadı")
    return images


def _process_video(
    session, obs: Observation, created: list[str] | None = None, images: list[Image.Image] | None = None,
    seen_at: datetime | None = None,
) -> None:
    """8 GB VRAM için her modeli tüm karelerde kullanıp sonraki aşamadan önce boşalt. process_observation kareleri
    ve çekim zamanını GPU kilidini almadan önce hazırlar; verilmezlerse burada okunur."""
    s = get_settings()
    if images is None:
        images = _extract_frames(obs, s)
    if seen_at is None:
        seen_at = _capture_time(obs, s)

    catalog = _prepare_catalog(session, obs, s, seen_at)
    v = vision()
    unload_ollama_if_loaded(s.ollama_url)
    frames = []
    try:
        for image in images:
            frame = _Frame.prepare(image, s.max_image_side)
            _detect_frame(v, frame, catalog)
            frames.append(frame)
        v.unload_detector()
        if s.specialists_enabled:
            _supplement(v, frames, catalog)
        _resolve_twins(frames, catalog, s)

        for frame in frames:
            if frame.dets:
                frame.depth = v.depth_map(frame.work_img)
        v.unload_depth()

        for frame in frames:
            _match_frame(v, frame, catalog, obs, s.match_threshold)
            frame.dets = []  # Eşleştirmeden sonra kullanılmayan maskeleri bırak.
        _try_photo_search(v, frames, obs, catalog, s)
    finally:
        # DINOv2 dahil tüm modelleri VLM'den önce ve hata durumunda da boşalt.
        v.unload()

    if s.vlm_enabled or s.vlm_missing_items_enabled or catalog.reference_items:
        with vlm_budget(s.vlm_budget_seconds):
            _video_vlm(session, frames, obs, catalog)
    _try_shelf_ocr(frames, obs, catalog, s)
    # VLM'in sonradan eklediği kutusuz tespitler de kendi karelerini korur.
    source_frames = {id(sg): frame for frame in frames for sg in frame.sightings}
    for frame in frames:
        _drop_near_undecided(frame)
    per_frame = [frame.sightings for frame in frames]
    located = consolidate_video_sightings(per_frame)
    twins = video_twins(located, per_frame, catalog.item_prompts, {it.id for it in catalog.books})
    for item_id, kept in twins.items():
        log.info("Video gözlemi %s: eşya %s ikiz sayıldı, eşya %s tutuldu", obs.id, item_id, kept)
    located = [sg for sg in located if sg.item_id not in twins]
    for sg in located:
        _save_evidence(sg, source_frames[id(sg)], catalog, s.media_dir, created)
    session.add_all(located)


def _match_shelf_titles(
    image: Image.Image, box: Box, names: list[str], catalog: list[tuple[int, list[str]]],
    readings: list[str] | None = None, usage: TokenUsage | None = None,
) -> list[int]:
    """Raf şeridini oku ve katalogla eşleştir. Dikey sırtlar iki yönde de basılabilir: ilk yön hiçbir kayıtlı kitapla
    eşleşmezse ters yönü dene. Katalog VLM'e gönderilmez, karar burada verilir."""
    # Dikey pay şeride zaten eklendi.
    options = {"usage": usage} if usage is not None else {}
    raw = read_book_spines(image, box, names, orientation="shelf", pad_frac=0, **options)
    if readings is not None:
        readings.extend(raw)
    matched = match_spine_titles(raw, catalog)
    if catalog and not matched and not vlm_budget_exhausted() and has_vertical_spines(image, box, pad_frac=0):
        raw = read_book_spines(image, box, names, orientation="shelf", pad_frac=0, reverse=True, **options)
        if readings is not None:
            readings.extend(raw)
        matched = match_spine_titles(raw, catalog)
    return matched


def read_shelf_bands(
    image: Image.Image, shelf: Box, levels: int, anchor_id: int, confidence: float,
    catalog: list[tuple[int, list[str]]], lines: list[SpineLine] | None, *,
    work_height: int | None = None, to_orig: float = 1.0, usage: TokenUsage | None = None,
) -> list[tuple[int, int | None, list[float]]]:
    """Çalışma ölçeğinde bantları belirle. Özgün çözünürlükteki okumadan eşleşmeleri ve ham satırları al."""
    names = [variants[0] for _, variants in catalog if variants]
    clipped = is_edge_clipped(shelf, work_height or image.height)
    found = []
    for level, band in shelf_band_boxes(shelf, levels):
        if vlm_budget_exhausted():
            break
        band = scale_box(band, to_orig)
        raw: list[str] | None = [] if lines is not None else None
        matched = _match_shelf_titles(image, band, names, catalog, raw, usage)
        bbox = [band.x1, band.y1, band.x2, band.y2]
        known_level = None if clipped else level
        if lines is not None and raw:
            lines.extend(SpineLine(text, anchor_id, known_level, bbox, confidence) for text in raw)
        found.extend((item_id, known_level, bbox) for item_id in matched)
    return found


def _read_book_spines(
    image, work_img, obs, catalog, stacks, book_boxes, anchor_boxes, anchor_by_id, anchor_conf, depth, to_orig,
    seen_at=None, lines: list[SpineLine] | None = None,
) -> list[Sighting]:
    """Vision boşaltıldıktan sonra aynı katalogla tüm bölgeleri oku, çelişen konumları ele."""
    shelf_ids = _shelf_ids(anchor_by_id)
    shelves = {aid: box for aid, box in anchor_boxes.items() if aid in shelf_ids}
    surfaces = [box for aid, box in anchor_boxes.items() if aid not in shelf_ids]
    found = []
    for aid, shelf in shelves.items():
        for item_id, level, bbox in read_shelf_bands(
            image, shelf, anchor_by_id[aid].shelf_levels, aid, anchor_conf[aid], catalog, lines,
            work_height=work_img.height, to_orig=to_orig,
        ):
            detail = {"source": "vlm_spine"} if level is None else {"shelf_level": level, "source": "vlm_spine"}
            found.append(Sighting(
                item_id=item_id, observation_id=obs.id, anchor_id=aid, relation=Relation.inside, detail=detail,
                bbox=bbox, confidence=anchor_conf[aid], seen_at=seen_at,
            ))
    if not catalog:
        return []  # liste yalnızca raflardan çıkar, masadaki yığınları ayrıca okuma
    names = [variants[0] for _, variants in catalog if variants]

    def on_shelf(box: Box) -> bool:
        """Rafın önündeki masada durduğu düzlemle doğrulanan kitap raf içi sayılmaz, kendi bölgesinde okunur."""
        return (any(inside_shelf(box, sh) for sh in shelves.values())
                and not on_verified_surface(box, surfaces, depth))

    outside = [(b, c) for b, c in book_boxes if not on_shelf(b)]
    piles: list[tuple[list[Sighting], int]] = []  # (yığının kayıtları, okunan ve sayılan kitap sayısı)
    for region in merge_book_regions([b for b, _ in outside]):
        region = with_depth(region, depth)
        if on_shelf(region):
            continue
        if vlm_budget_exhausted():
            break
        raw = read_book_spines(image, scale_box(region, to_orig), names, orientation="stack")
        matched = match_spine_titles(raw, catalog)
        if not matched:
            continue
        # Konum ve olası evet/hayır sorusu bütün yığın için ortaktır.
        conf = max(c for b, c in outside if _overlap(b, region) > 0)
        place = _locate(
            matched[0], obs, region, anchor_boxes, anchor_by_id, conf, depth, to_orig, img_h=work_img.height,
            seen_at=seen_at,
        )
        _ask_vlm(work_img, [(place, region, "stack of books")], anchor_boxes, anchor_by_id, depth)
        if place.relation != Relation.on:
            continue
        pile = []
        for item_id in matched:
            memberships = [st.id for st in stacks if any(m.item_id == item_id for m in st.members)]
            pile.append(Sighting(
                item_id=item_id, observation_id=obs.id, anchor_id=place.anchor_id, relation=place.relation,
                detail={**place.detail, "source": "vlm_spine"},
                stack_id=memberships[0] if len(memberships) == 1 else None,
                bbox=place.bbox, confidence=place.confidence, seen_at=seen_at,
            ))
        found.extend(pile)
        detected = count_books([
            b for b, _ in outside if region.x1 <= b.cx <= region.x2 and region.y1 <= b.cy <= region.y2
        ])
        if detected == len(raw) >= 2:
            piles.append((pile, detected))

    counts = Counter(sg.item_id for sg in found)
    for pile, size in piles:
        # Sıra ancak görülen, okunan ve kaydedilen kitap sayısı aynıysa güvenilirdir. Tanınmayan veya başka yerde de
        # okunan tek bir kitap bile altındakilerin sırasını kaydırır.
        if sum(counts[sg.item_id] == 1 for sg in pile) == size:
            for pos, sg in enumerate(pile, 1):
                sg.detail = {**sg.detail, "stack_position": pos, "stack_size": size}
    return _agreeing_books(found)


def _agreeing_books(found: list[Sighting]) -> list[Sighting]:
    """Örtüşen iki bant aynı kitabı gösterebilir. Yalnızca kat çelişiyorsa kitaplığı koru, yer çelişiyorsa ele."""
    unique = {}
    conflicts = set()
    for sg in found:
        first = unique.setdefault(sg.item_id, sg)
        if (first.anchor_id, first.relation) != (sg.anchor_id, sg.relation):
            conflicts.add(sg.item_id)
        elif first is not sg:
            first.detail.pop("shelf_level", None)
    return [sg for item_id, sg in unique.items() if item_id not in conflicts]


def _read_shelves_by_ocr(frames: list[_Frame], obs: Observation, catalog: _Catalog) -> None:
    """Görsel modelden sonra hiçbir karede yeri bulunamayan kayıtlı kitapları raflarda ikinci okuyucuyla ara."""
    located = {sg.item_id for frame in frames for sg in frame.sightings if sg.relation is not None}
    # Bulunmuş kitaplar da katalogda kalır: benzer adlı eksik kitap onların sırtına yazılmasın.
    names = [(it.id, titles) for it in catalog.books if (titles := spine_ocr.searchable([it.name, *it.aliases]))]
    missing = {item_id for item_id, _ in names} - located
    views = [frame for frame in frames if not catalog.shelf_ids.isdisjoint(frame.anchor_boxes)]
    if not missing or not views:
        return
    if len(views) > OCR_FRAMES:
        views.sort(key=lambda f: (_book_coverage(f, catalog), sharpness_score(f.image)), reverse=True)
    reader = spine_ocr.SpineReader()
    deadline = time.monotonic() + OCR_SECONDS
    for frame in views[:OCR_FRAMES]:
        found = []
        for aid in sorted(catalog.shelf_ids & frame.anchor_boxes.keys()):
            if time.monotonic() > deadline:  # başlanan raf bitirilir: yarım okumada kat çelişkisi görülmez
                break
            shelf = frame.anchor_boxes[aid]
            clipped = is_edge_clipped(shelf, frame.work_img.height)
            for level, band in shelf_band_boxes(shelf, catalog.anchor_by_id[aid].shelf_levels):
                band = scale_box(band, frame.to_orig)
                try:
                    strip = crop_region(frame.image, band, pad_frac=0, max_side=0)
                except ValueError:
                    continue
                matched = match_spine_titles(reader.read(strip), names, min_ratio=spine_ocr.MATCH_RATIO)
                detail = {"source": "ocr_spine"} if clipped else {"shelf_level": level, "source": "ocr_spine"}
                found.extend(Sighting(
                    item_id=item_id, observation_id=obs.id, anchor_id=aid, relation=Relation.inside,
                    detail=dict(detail), bbox=[band.x1, band.y1, band.x2, band.y2],
                    confidence=frame.anchor_conf[aid], seen_at=catalog.seen_at,
                ) for item_id in matched if item_id in missing)
        frame.sightings.extend(_agreeing_books(found))


def _try_shelf_ocr(frames: list[_Frame], obs: Observation, catalog: _Catalog, s: Settings) -> None:
    """İsteğe bağlı adımın hatası, bulunmuş konumları kaybettirmesin."""
    if not s.book_ocr_enabled:
        return
    try:
        _read_shelves_by_ocr(frames, obs, catalog)
    except JobTimeoutException:
        raise
    except Exception as exc:
        log.warning("gözlem %s: raflar ikinci kez okunamadı (%s)", obs.id, type(exc).__name__, exc_info=True)


def _vlm_anchor(box: Box, anchor_boxes: dict[int, Box], anchor_by_id: dict[int, Anchor]) -> int | None:
    """Eşyayla en çok örtüşen, VLM'e sormaya değer raf dışı çapa."""
    for aid, abox in sorted(anchor_boxes.items(), key=lambda kv: -_overlap(box, kv[1])):
        if not is_shelf(anchor_by_id[aid].shelf_levels) and vlm_candidate(box, abox):
            return aid
    return None


def _neighbor_names(
    box: Box, anchor_boxes: dict[int, Box], anchor_by_id: dict[int, Anchor], exclude: int | None, depth,
) -> list[str]:
    near = neighbors(box, anchor_boxes, exclude=exclude, depth=depth, shelves=_shelf_ids(anchor_by_id))
    return [anchor_by_id[i].name for i in near]


def _clear_location(sg: Sighting) -> None:
    sg.relation = sg.anchor_id = None
    sg.detail = {**(sg.detail or {}), "neighbors": []}


def _ask_vlm(
    image: Image.Image, uncertain: Iterable[tuple[Sighting, Box, str]], anchor_boxes: dict[int, Box],
    anchor_by_id: dict[int, Anchor], depth: np.ndarray | None = None,
) -> None:
    """Vision boşaltıldıktan sonra belirsiz ve örtüşen nesneleri seçilen VLM'e sor. Süre bütçesi dolduysa soru
    atlanır ve VLM'e ulaşılamamış gibi davranılır: geometrinin kesin konumları ve önceki yanıtlar aynen kalır."""
    for sg, box, item_prompt in uncertain:
        if sg.relation in (Relation.on, Relation.inside):
            continue
        aid = _vlm_anchor(box, anchor_boxes, anchor_by_id)
        if aid is None:
            continue
        anchor_prompt = prompt_list(anchor_by_id[aid].detector_prompt)[0]
        answer = None if vlm_budget_exhausted() else ask_on(image, box, item_prompt, anchor_prompt)
        log.warning("VLM: %s / %s -> %s", item_prompt, anchor_prompt, answer)
        if not answer:
            # Çapanın kutusuyla örtüşen eşyada kalan "altında"/"yanında" yalnızca kutu tahminidir, kaydetme.
            _clear_location(sg)
            continue
        _place_on(sg, aid, _neighbor_names(box, anchor_boxes, anchor_by_id, aid, depth), "vlm")


def _place_on(sg: Sighting, anchor_id: int, near: list[str], source: str) -> None:
    """Görsel modelin "üstünde" kararını yaz."""
    sg.anchor_id, sg.relation = anchor_id, Relation.on
    # Komşular geometri kararına göre hesaplanmıştı: "masa üstünde, masa yanında" çelişkisi kalmasın.
    detail = {key: value for key, value in (sg.detail or {}).items() if key != "neighbors"}
    if near:
        detail["neighbors"] = near
    # Referansla iki adımda doğrulanan eşyanın sabit güvenini ve kimlik kaynağını koru.
    if detail.get("source") != "vlm_reference":
        detail["source"] = source
        sg.confidence = float(sg.confidence) * 0.8
    sg.detail = detail


def _weak_entries(frame: _Frame) -> list[tuple[Sighting, Box, str]]:
    """Geometrinin ve konum sorusunun "üstünde" veya "içinde" diyemediği eşyalar."""
    return [entry for entry in frame.uncertain if entry[0].relation not in (Relation.on, Relation.inside)]


def _surface_anchor(session: Session, room_id: int, catalog: _Catalog, surface: str) -> Anchor:
    """Odanın zemin veya duvar rafı çapası. İlk karara kadar yoktur, kullanıcının aynı adlı mobilyası da olabilir."""
    kind = next(kind for kind in SURFACE_KINDS if kind.type == surface)
    anchors = catalog.anchor_by_id.values()
    anchor = next((a for a in anchors if surface_kind(a.detector_prompt) == kind), None) or next(
        (a for a in anchors if name_key(a.name) == name_key(kind.name)), None)
    if anchor is None:
        anchor = Anchor(room_id=room_id, name=kind.name, detector_prompt=kind.detector_prompt)
        session.add(anchor)
        session.flush()  # kimlik oylamada gerekir, kalıcı olması yine işin tek commit'ine bağlıdır
        catalog.anchor_by_id[anchor.id] = anchor
    return anchor


def _ask_surfaces(
    session: Session, frames: list[_Frame], obs: Observation, catalog: _Catalog, s: Settings,
    sharpness: Callable[[_Frame], float] = lambda frame: 0.0,
) -> None:
    """Yeri kesinleşmeyen eşyaları en net karelerinde "yerde mi, duvar rafında mı" diye sor. Kareler çelişirse veya
    model başka bir yer söylerse geometrinin kararına dokunma."""
    if not s.surface_check_active or obs.room_id is None:
        return
    confirmed = confirmed_items([frame.sightings for frame in frames])
    pending: dict[int, list[tuple[_Frame, tuple[Sighting, Box, str]]]] = defaultdict(list)
    for frame in frames:
        for entry in _weak_entries(frame):
            if entry[0].item_id not in confirmed:
                pending[entry[0].item_id].append((frame, entry))
    if not pending or vlm_budget_exhausted():
        return
    # Yerel Ollama tek istek işler, sıradaki istek kendi süresini beklerken tüketmesin.
    with VlmPool(SURFACE_WORKERS if s.vlm_provider == "openai_compat" else 1) as pool:
        asked = {}
        for item_id, candidates in pending.items():
            candidates.sort(key=lambda c: sharpness(c[0]), reverse=True)
            asked[item_id] = [
                (frame, sg, box, pool.submit(ask_surface, frame.work_img, box, prompt))
                for frame, (sg, box, prompt) in candidates[:VIDEO_VLM_FRAMES]
            ]
        answers = {item_id: [pool.result(entry[3]) for entry in entries] for item_id, entries in asked.items()}
    for item_id, entries in asked.items():
        given = {answer for answer in answers[item_id] if answer}
        log.warning("gözlem %s: eşya %s yer sorusu -> %s", obs.id, item_id, answers[item_id])
        if len(given) != 1 or not given <= set(SURFACES):
            continue
        anchor = _surface_anchor(session, obs.room_id, catalog, given.pop())
        placed = set()
        for (frame, sg, box, _), answer in zip(entries, answers[item_id], strict=True):
            if answer:
                near = _neighbor_names(box, frame.anchor_boxes, catalog.anchor_by_id, anchor.id, frame.depth)
                _place_on(sg, anchor.id, near, "vlm_surface")
                placed.add(id(sg))
        # Sorulmayan karelerdeki "masanın yanında" oyları bu kararı bastırmasın.
        for sg in (sg for frame in frames for sg in frame.sightings if sg.item_id == item_id and id(sg) not in placed):
            if sg.relation not in (None, Relation.on, Relation.inside):
                _clear_location(sg)


def _overlap(a, b) -> float:
    return x_overlap(a, b) * y_overlap(a, b) / max(a.w * a.h, 1e-6)


def _locate(
    item_id, obs, box, anchor_boxes, anchor_by_id, confidence, depth=None, to_orig: float = 1.0, *,
    img_h: float | None = None, seen_at: datetime | None = None,
) -> Sighting:
    """Geometri `box` (işlenen görüntü koordinatı) ile; kaydedilen bbox `to_orig` ile orijinal görüntüye çevrilir.
    `img_h`: işlenen görüntünün yüksekliği, kadrajdan kesilen kitaplıkta raf katını yazmamak için."""
    detail: dict = {}
    relation, anchor_id = None, None
    shelves = _shelf_ids(anchor_by_id)
    shelf_id = next((aid for aid, abox in anchor_boxes.items() if aid in shelves and inside_shelf(box, abox)), None)
    if shelf_id is None:
        found = best_anchor(box, anchor_boxes, depth, shelves)
        if found:
            anchor_id, relation, _ = found
        if relation in (Relation.under, Relation.next_to) and surface_undecided(box, anchor_boxes[anchor_id], depth):
            # Düzlemsiz maskede "üstünde" kanıtlanamadı. VLM adayı kalsın, "altında" diye kaydedilmesin.
            relation, anchor_id = None, None
    elif not on_verified_surface(box, [b for aid, b in anchor_boxes.items() if aid not in shelves], depth):
        relation, anchor_id = Relation.inside, shelf_id
        shelf = anchor_boxes[shelf_id]
        if img_h is None or not is_edge_clipped(shelf, img_h):
            detail["shelf_level"] = shelf_level(box, shelf, anchor_by_id[shelf_id].shelf_levels)
    # Hem raf kutusunun içinde hem masanın üstünde: hangisi olduğu belirsiz, VLM'e sorulur veya kaydedilmez.
    if near := _neighbor_names(box, anchor_boxes, anchor_by_id, anchor_id, depth):
        detail["neighbors"] = near
    return Sighting(
        item_id=item_id,
        observation_id=obs.id,
        anchor_id=anchor_id,
        relation=relation,
        detail=detail,
        bbox=[box.x1 * to_orig, box.y1 * to_orig, box.x2 * to_orig, box.y2 * to_orig],
        confidence=float(confidence),
        seen_at=seen_at,
    )

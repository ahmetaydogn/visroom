"""GPU worker işleri. RQ ile çağrılır: app.worker.pipeline.process_observation(id)."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image
from sqlalchemy import select, union_all
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from ..config import Settings, get_settings
from ..db import SessionLocal
from ..gpulock import gpu_lock, unload_ollama_if_loaded
from ..media import resolve_media_path, save_evidence_image
from ..models import Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Sighting, Stack
from ..spatial import (
    Box, best_anchor, group_stacks, inside_shelf, merge_book_regions, neighbors, select_anchor_parts,
    shelf_band_boxes, shelf_level, support_chain, vlm_candidate, x_overlap, y_overlap,
)
from ..textmatch import match_spine_titles, prompt_list, tokens
from .matching import assign_greedy, compatible_item_costs, cosine_distance
from .video import consolidate_video_sightings, extract_keyframes, sharpness_score
from .vision import (
    Detection, Vision, crop, open_image, resize_for_inference, scale_box, select_reference_box,
    select_shelf_with_fallback, with_depth,
)
from .vlm import ask_on, find_missing_items, read_book_spines

log = logging.getLogger("visroom.worker")
_vision: Vision | None = None


def vision() -> Vision:
    global _vision
    if _vision is None:
        _vision = Vision()
    return _vision


def embed_reference(reference_id: int) -> None:
    """Referans fotoğraftaki eşyayı kırp ve gömmesini kaydet."""
    s = get_settings()
    with gpu_lock():
        try:
            with SessionLocal() as session:
                ref = session.get(ItemReference, reference_id)
                if ref is None:  # iş kuyruktayken kayıt silinmiş olabilir
                    log.warning("referans %s bulunamadı, gömme atlandı", reference_id)
                    return
                image = open_image(ref.image_path)
                unload_ollama_if_loaded(s.ollama_url)
                # Tespit küçültülmüş görüntüde; DINOv2 kırpması orijinalden (küçük eşyada detay kaybolmasın).
                work_img, scale = resize_for_inference(image, s.max_image_side)
                prompts = prompt_list(ref.item.detector_prompt)
                ref_imgsz = min(640, s.detect_imgsz)
                dets = vision().detect(work_img, prompts, imgsz=ref_imgsz)
                if not dets and s.detect_imgsz != ref_imgsz:
                    dets = vision().detect(work_img, prompts, imgsz=s.detect_imgsz)
                vision().unload_detector()
                best = select_reference_box(dets, work_img.size)
                target = crop(image, scale_box(best, 1.0 / scale)) if best is not None else image
                ref.embedding = vision().embed([target])[0]
                session.commit()
        except Exception:
            log.exception("referans %s gömmesi başarısız", reference_id)
            raise
        finally:
            if s.unload_models_after_job:
                vision().unload()


def process_observation(observation_id: int) -> None:
    s = get_settings()
    with SessionLocal() as session:
        obs = session.get(Observation, observation_id)
        if obs is None:  # iş kuyruktayken kayıt silinmiş olabilir; kilit almaya ve modelleri yüklemeye gerek yok
            log.warning("gözlem %s bulunamadı, işlem atlandı", observation_id)
            return
        # Kilit: api'deki /ask (Ollama LLM) ile aynı anda GPU kullanılmasın.
        is_video = obs.source == ObservationSource.video
        created: list[str] = []
        with (gpu_lock(timeout=900) if is_video else gpu_lock()):
            try:
                if is_video:
                    _process_video(session, obs, created)
                else:
                    _process_photo(session, obs, created)
                obs.status = "done"
                session.commit()
            except Exception as e:  # iş düşse bile kaydı işaretle
                for path in created:
                    try:
                        Path(path).unlink(missing_ok=True)
                    except OSError:
                        log.warning("gözlem %s: kanıt dosyası silinemedi", observation_id, exc_info=True)
                try:
                    session.rollback()
                    obs.status = "failed"
                    # SQL hata metnindeki parametreler yerel dosya yollarını içerebilir.
                    obs.error = "Gözlem kaydedilemedi." if isinstance(e, SQLAlchemyError) else repr(e)[:1000]
                    session.commit()
                except Exception:
                    log.exception("gözlem %s: hata durumu kaydedilemedi", observation_id)
                raise
            finally:
                if not is_video and s.unload_models_after_job:
                    vision().unload()

        # Başarılı kaydın hata yoluna bir daha girme. Kanıtlar artık kalıcıdır.
        try:
            if is_video and s.video_delete_raw_after_process and obs.image_path:
                _delete_raw_video(session, obs, s.media_dir)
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


@dataclass
class _Catalog:
    """Gözlemin bütün karelerinde aynı kalan kayıtlar ve tespit istemleri."""
    anchor_by_id: dict[int, Anchor]
    anchors_by_prompt: dict[str, list[Anchor]]
    stacks: list[Stack]
    books: list[Item]
    prompt_owners: Counter[str]
    main_prompts: list[str]
    support_only: list[str]
    no_chain: set[str]
    item_names: dict[int, str]
    item_prompts: dict[int, set[str]]
    refs: dict[int, list[list[float]]]
    no_ref: list[Item]
    no_ref_owners: Counter[str]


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

    @classmethod
    def prepare(cls, image: Image.Image, max_side: int) -> _Frame:
        work_img, scale = resize_for_inference(image, max_side)
        return cls(image, work_img, 1.0 / scale)


def _prepare_catalog(session, obs: Observation, s: Settings) -> _Catalog:
    anchors = session.scalars(select(Anchor).where(Anchor.room_id == obs.room_id)).all()
    items = session.scalars(select(Item)).all()
    stacks = session.scalars(select(Stack)).all()
    stack_item_ids = {m.item_id for st in stacks for m in st.members}
    # "open notebook" bir kitap istemi değildir.
    books = [it for it in items if it.id in stack_item_ids or {"book", "books"}.intersection(tokens(it.detector_prompt))]

    # Her çapa/eşya virgülle birden çok istem taşıyabilir ("bottle, plastic bottle").
    prompt_owners = Counter(p for x in [*anchors, *items] for p in prompt_list(x.detector_prompt))
    prompts = set(prompt_owners)
    if stacks or books:
        prompts.update(("book", "books"))
    # Çeldiriciler (monitör, lamba) eşyalarla AYNI geçişte: monitör "laptop", lamba "microphone" kutusu olmasın.
    # Kullanıcının çapa/eşya istemiyle çakışanlar çeldirici sayılmaz (o istemin tespiti normal kullanılır).
    extra_distractors = {p for raw in s.distractor_prompts for p in prompt_list(raw)} - prompts
    # Destek zinciri istemleri AYRI geçişte: aynı sözlükte olurlarsa eşyaların tespitini çalarlar
    # (YOLOE her kutuya tek sınıf verir: şişe "bottle" olunca "water bottle" eşyası bulunamaz).
    support_only = sorted(set(s.support_prompts) - prompts - extra_distractors)
    anchors_by_prompt: dict[str, list[Anchor]] = defaultdict(list)
    for a in anchors:
        anchors_by_prompt[a.detector_prompt].append(a)
    anchor_prompts = {p for a in anchors for p in prompt_list(a.detector_prompt)}
    tracked = sorted((i for i in items if i.id not in stack_item_ids), key=lambda i: i.id)
    item_prompts = {it.id: set(prompt_list(it.detector_prompt)) for it in tracked}
    refs = {it.id: [list(r.embedding) for r in it.references if r.embedding is not None] for it in tracked}
    refs = {item_id: embs for item_id, embs in refs.items() if embs}
    # Katalogda tek kitap olsa bile kutudan hangi kitap olduğu anlaşılamaz.
    book_ids = {it.id for it in books}
    no_ref = [it for it in tracked if it.id not in refs and it.id not in book_ids]
    return _Catalog(
        anchor_by_id={a.id: a for a in anchors}, anchors_by_prompt=anchors_by_prompt, stacks=stacks, books=books,
        prompt_owners=prompt_owners, main_prompts=sorted(prompts | extra_distractors), support_only=support_only,
        no_chain=anchor_prompts | extra_distractors, item_names={it.id: it.name for it in items},
        item_prompts=item_prompts, refs=refs, no_ref=no_ref,
        no_ref_owners=Counter(p for it in no_ref for p in item_prompts[it.id]),
    )


def _detect_frame(v: Vision, frame: _Frame, catalog: _Catalog) -> None:
    dets = v.detect(frame.work_img, catalog.main_prompts)
    if catalog.support_only:
        dets += v.detect(frame.work_img, catalog.support_only)

    # Yakın çekim yedeğini derinlik modelini yüklemeden, YOLOE hâlâ bellekteyken dene.
    for prompt, group in catalog.anchors_by_prompt.items():
        if len(group) != 1 or not group[0].shelf_levels:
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
    frame.dets = dets


def _match_frame(v: Vision, frame: _Frame, catalog: _Catalog, obs: Observation, threshold: float) -> None:
    """Fotoğraf ve video için aynı çapa, destek zinciri, eşya ve yığın kurallarını uygula."""
    image, to_orig, dets, depth = frame.image, frame.to_orig, frame.dets, frame.depth
    boxes = [with_depth(d.box, depth) for d in dets]

    # 1) Çapaları bul. Aynı sınıftan birden çok çapa varsa gömme ile ayırt et.
    by_prompt: dict[str, list[int]] = defaultdict(list)
    for idx, d in enumerate(dets):
        by_prompt[d.prompt].append(idx)

    def candidates(prompt_text: str) -> list[int]:
        """Bir istem metninin (eşanlamlılarıyla) tespitleri, güvene göre azalan."""
        idx = {i for p in prompt_list(prompt_text) for i in by_prompt.get(p, [])}
        return sorted(idx, key=lambda i: -dets[i].conf)
    anchor_boxes, anchor_conf = frame.anchor_boxes, frame.anchor_conf
    used: set[int] = set()
    for prompt, group in catalog.anchors_by_prompt.items():
        cand = candidates(prompt)
        if not cand:
            continue
        if len(group) == 1:
            # Tek çapa: örtüşen parçalarını birleştir (YOLOE büyük masayı parça parça verebilir).
            # Yalnızca gerçekten birleşen parçalar "kullanıldı" sayılır: örtüşüp düzlem şartından kalanlar
            # (masanın arkasıyla sehpayı kapsayan tespit) başka bir eşyaya/çapaya aday kalır.
            main, merged, taken = select_anchor_parts(
                boxes, {i: dets[i].conf for i in cand}, depth, shelf=bool(group[0].shelf_levels),
            )
            if taken:
                boxes[main] = with_depth(merged, depth)
                used.update(taken)
            pairs = {group[0].id: main}
        elif any(a.embedding is None for a in group):
            pairs = dict(zip([a.id for a in group], cand))
        else:
            embs = dict(zip(cand, v.embed([crop(image, scale_box(boxes[i], to_orig)) for i in cand])))
            costs = {(a.id, i): cosine_distance(list(a.embedding), embs[i]) for a in group for i in cand}
            pairs = assign_greedy(costs, max_cost=1.0)
        for anchor_id, det_idx in pairs.items():
            anchor_boxes[anchor_id] = boxes[det_idx]
            anchor_conf[anchor_id] = dets[det_idx].conf
            used.add(det_idx)
    anchor_by_id = catalog.anchor_by_id

    # 1b) Destek zinciri: masanın üstündeki her şey (klavye, kitap, eşyalar) masanın destek bölgesine eklenir.
    #     Kitaplıkta yapılmaz: raftaki kitaplar "içinde"dir, inside_shelf ele alır.
    #     Çapa sınıfındaki fazladan tespitler (ör. sehpanın "desk" diye ikinci tespiti) ve çeldiriciler
    #     (duvara asılı monitör, lamba) zincire girmez.
    others = [boxes[i] for i, d in enumerate(dets) if d.prompt not in catalog.no_chain]
    for aid, abox in list(anchor_boxes.items()):
        if abox.mask is not None and not anchor_by_id[aid].shelf_levels:
            anchor_boxes[aid] = replace(abox, support=support_chain(abox, others, depth))

    # 2) Eşyaları bul (yığın üyesi kitaplar hariç, onlar 3. adımda).
    sightings, uncertain = frame.sightings, frame.uncertain
    item_prompts, refs = catalog.item_prompts, catalog.refs

    def add_sighting(item_id: int, det_idx: int, confidence: float, **detail) -> None:
        used.add(det_idx)
        sg = _locate(item_id, obs, boxes[det_idx], anchor_boxes, anchor_by_id, confidence, depth, to_orig)
        sg.detail = {**sg.detail, **detail}
        sightings.append(sg)
        uncertain.append((sg, boxes[det_idx], dets[det_idx].prompt))

    # 2a) Referans fotoğrafı olanlar tek havuzda yarışır: ortak istemli ("bottle") tespiti, sırası önce gelen
    #     değil, referansı en yakın olan eşya alır.
    ref_prompts = {p for item_id in refs for p in item_prompts[item_id]}
    cand = [i for i, d in enumerate(dets) if i not in used and d.prompt in ref_prompts]
    if cand:
        embs = dict(zip(cand, v.embed([crop(image, scale_box(boxes[i], to_orig)) for i in cand])))
        costs = compatible_item_costs(embs, {i: dets[i].prompt for i in cand}, refs, item_prompts)
        for item_id, det_idx in assign_greedy(costs, threshold).items():
            cost = costs[(item_id, det_idx)]
            add_sighting(item_id, det_idx, max(0.0, 1.0 - cost), match_distance=round(cost, 4))

    # 2b) Referansı olmayanlar kalan tespitlerden en güvenlisini alır; yalnızca başka bir referanssız eşyayla
    #     paylaşılmayan istemlerde (paylaşılanda hangisi olduğu bilinemez, rastgele atanmaz).
    for it in catalog.no_ref:
        cand = [i for i, d in enumerate(dets) if i not in used and d.prompt in item_prompts[it.id]]
        unique = [i for i in cand if catalog.no_ref_owners[dets[i].prompt] == 1]
        if unique:
            best = max(unique, key=lambda i: dets[i].conf)
            add_sighting(it.id, best, dets[best].conf * 0.7)
        elif cand:
            log.warning(
                "gözlem %s: eşya %s atlandı, istemi (%s) referanssız başka bir eşyayla ortak; referans fotoğrafı ekleyin",
                obs.id, it.id, ", ".join(sorted({dets[i].prompt for i in cand})),
            )

    # 3) Kitap yığınları: kayıtlı yığının kitap sayısına en yakın tespit edilen yığını eşle.
    book_idx = [i for i in by_prompt.get("book", []) if i not in used]
    groups = [[book_idx[j] for j in g] for g in group_stacks([boxes[i] for i in book_idx])]
    for st in catalog.stacks:
        if not groups or not st.members:
            continue
        g = min(groups, key=lambda g: abs(len(g) - len(st.members)))
        if len(g) != len(st.members):
            continue  # emin değiliz, kaydetme
        groups.remove(g)
        size = len(st.members)
        for member, det_idx in zip(st.members, g):  # ikisi de üstten alta sıralı
            sg = _locate(
                member.item_id, obs, boxes[det_idx], anchor_boxes, anchor_by_id, dets[det_idx].conf, depth, to_orig
            )
            sg.stack_id = st.id
            sg.detail = {**sg.detail, "stack_position": member.position, "stack_size": size}
            sightings.append(sg)

    frame.book_boxes = [(boxes[i], d.conf) for i, d in enumerate(dets) if d.prompt in ("book", "books")]


def _missing_books(frame: _Frame, catalog: _Catalog) -> list[tuple[int, list[str]]]:
    known = {sg.item_id for sg in frame.sightings if sg.relation is not None}
    return [(it.id, [it.name, *it.aliases]) for it in catalog.books if it.id not in known]


def _read_frame_books(frame: _Frame, obs: Observation, catalog: _Catalog, missing: list[tuple[int, list[str]]]) -> None:
    frame.sightings.extend(_read_book_spines(
        frame.image, frame.work_img, obs, missing, catalog.stacks, frame.book_boxes, frame.anchor_boxes,
        catalog.anchor_by_id, frame.anchor_conf, frame.depth, frame.to_orig,
    ))


def _missing_items(frame: _Frame, catalog: _Catalog) -> list[tuple[Item, str]]:
    """Konumu belirsiz olsa bile tespit edilmiş eşyayı tekrar sorma."""
    seen = {sg.item_id for sg in frame.sightings}
    missing = []
    for it in catalog.no_ref:
        # Gömme bekleyen referanslar henüz catalog.refs içinde değildir.
        if it.id in seen or it.references:
            continue
        prompts = catalog.item_prompts[it.id]
        if prompts and all(catalog.no_ref_owners[p] == 1 for p in prompts):
            missing.append((it, prompt_list(it.detector_prompt)[0]))
    return missing


def _missing_item_anchors(frame: _Frame, catalog: _Catalog) -> dict[str, int]:
    """Karede tek bir raf dışı çapayı belirten birincil istemleri seç."""
    by_label = defaultdict(list)
    for aid in frame.anchor_boxes:
        anchor = catalog.anchor_by_id[aid]
        if not anchor.shelf_levels and (labels := prompt_list(anchor.detector_prompt)):
            by_label[labels[0]].append(aid)
    return {label: ids[0] for label, ids in by_label.items() if len(ids) == 1}


def _find_frame_missing_items(frame: _Frame, obs: Observation, catalog: _Catalog) -> None:
    anchors = _missing_item_anchors(frame, catalog)
    items = {label: it.id for it, label in _missing_items(frame, catalog)}
    if not anchors or not items:
        return
    matches = find_missing_items(frame.work_img, list(items), list(anchors))
    for item, anchor in matches.items():
        frame.sightings.append(Sighting(
            item_id=items[item], observation_id=obs.id, anchor_id=anchors[anchor], relation=Relation.on,
            detail={"source": "vlm_missing"}, bbox=None, confidence=0.65,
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
    except Exception:
        log.warning("gözlem %s: eşya %s için kanıt kaydedilemedi", sg.observation_id, sg.item_id, exc_info=True)


def _process_photo(session, obs: Observation, created: list[str] | None = None) -> None:
    """Tek fotoğrafı GPU kilidi altında işle."""
    s = get_settings()
    v = vision()
    frame = _Frame.prepare(open_image(obs.image_path), s.max_image_side)
    catalog = _prepare_catalog(session, obs, s)
    unload_ollama_if_loaded(s.ollama_url)
    _detect_frame(v, frame, catalog)
    v.unload_detector()
    if s.specialists_enabled:
        v.supplement_weak_frames([(frame.work_img, catalog.main_prompts, frame.dets)])
    dets = frame.dets
    log.warning(
        "gözlem %s: %d tespit: %s", obs.id, len(dets),
        ", ".join(f"{d.prompt}({d.conf:.2f})@{[round(c) for c in (d.box.x1, d.box.y1, d.box.x2, d.box.y2)]}" for d in dets),
    )
    frame.depth = v.depth_map(frame.work_img) if dets else None
    v.unload_depth()
    _match_frame(v, frame, catalog, obs, s.match_threshold)

    # Eksik eşya taraması tek başına açıkken de önce Vision boşaltılır.
    check_locations = s.vlm_enabled and bool(frame.uncertain or catalog.books)
    if frame.anchor_boxes and (check_locations or (s.vlm_missing_items_enabled and _missing_items(frame, catalog))):
        v.unload()
        if check_locations:
            _ask_vlm(frame.work_img, frame.uncertain, frame.anchor_boxes, catalog.anchor_by_id)
            missing = _missing_books(frame, catalog)
            if missing:
                _read_frame_books(frame, obs, catalog, missing)
        if s.vlm_missing_items_enabled:
            _find_frame_missing_items(frame, obs, catalog)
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
    regions = [box for aid, box in frame.anchor_boxes.items() if catalog.anchor_by_id[aid].shelf_levels]
    regions.extend(box for box, _ in frame.book_boxes)
    if not regions:
        return 0
    covered = np.zeros((frame.work_img.height, frame.work_img.width), dtype=bool)
    for box in regions:
        covered[max(0, round(box.y1)):round(box.y2), max(0, round(box.x1)):round(box.x2)] = True
    return int(np.count_nonzero(covered))


def _video_vlm(frames: list[_Frame], obs: Observation, catalog: _Catalog) -> None:
    """Konum doğrulama ve kitap okumadan sonra en net uygun karelerde eksik eşyaları ara."""
    s = get_settings()
    candidates = []
    for frame in frames:
        if not s.vlm_enabled or not frame.anchor_boxes:
            continue
        if any(sg.relation not in (Relation.on, Relation.inside) for sg, _, _ in frame.uncertain):
            _ask_vlm(frame.work_img, frame.uncertain, frame.anchor_boxes, catalog.anchor_by_id)
        if catalog.books:
            missing = _missing_books(frame, catalog)
            area = _book_coverage(frame, catalog) if missing else 0
            if area:
                candidates.append((area, sharpness_score(frame.image), frame, missing))

    candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
    for _, _, frame, missing in candidates[:3]:
        _read_frame_books(frame, obs, catalog, missing)

    if s.vlm_missing_items_enabled and s.video_max_missing_vlm_frames > 0:
        eligible = [
            frame for frame in frames
            if _missing_item_anchors(frame, catalog) and _missing_items(frame, catalog)
        ]
        eligible.sort(key=lambda frame: sharpness_score(frame.image), reverse=True)
        for frame in eligible[:s.video_max_missing_vlm_frames]:
            _find_frame_missing_items(frame, obs, catalog)


def _process_video(session, obs: Observation, created: list[str] | None = None) -> None:
    """8 GB VRAM için her modeli tüm karelerde kullanıp sonraki aşamadan önce boşalt."""
    s = get_settings()
    images = extract_keyframes(
        obs.image_path, fps=s.video_sample_fps, max_candidates=s.video_max_candidates, max_frames=s.video_max_frames,
        min_diff=s.video_min_frame_diff, min_sharpness_ratio=s.video_min_sharpness_ratio,
    )
    if not images:
        raise RuntimeError("videodan okunabilir kare çıkarılamadı")

    catalog = _prepare_catalog(session, obs, s)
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
            v.supplement_weak_frames([(f.work_img, catalog.main_prompts, f.dets) for f in frames])

        for frame in frames:
            if frame.dets:
                frame.depth = v.depth_map(frame.work_img)
        v.unload_depth()

        for frame in frames:
            _match_frame(v, frame, catalog, obs, s.match_threshold)
            frame.dets = []  # Eşleştirmeden sonra kullanılmayan maskeleri bırak.
    finally:
        # DINOv2 dahil tüm modelleri VLM'den önce ve hata durumunda da boşalt.
        v.unload()

    if s.vlm_enabled or s.vlm_missing_items_enabled:
        _video_vlm(frames, obs, catalog)
    # VLM'in sonradan eklediği kutusuz tespitler de kendi karelerini korur.
    source_frames = {id(sg): frame for frame in frames for sg in frame.sightings}
    located = consolidate_video_sightings([frame.sightings for frame in frames])
    for sg in located:
        _save_evidence(sg, source_frames[id(sg)], catalog, s.media_dir, created)
    session.add_all(located)


def _read_book_spines(
    image, work_img, obs, catalog, stacks, book_boxes, anchor_boxes, anchor_by_id, anchor_conf, depth, to_orig,
) -> list[Sighting]:
    """Vision boşaltıldıktan sonra aynı katalogla tüm bölgeleri oku, çelişen konumları ele."""
    names = [variants[0] for _, variants in catalog if variants]
    shelves = {aid: box for aid, box in anchor_boxes.items() if anchor_by_id[aid].shelf_levels}
    found = []
    for aid, shelf in shelves.items():
        for level, band in shelf_band_boxes(shelf, anchor_by_id[aid].shelf_levels):
            original = scale_box(band, to_orig)
            # Dikey pay şeride zaten eklendi.
            raw = read_book_spines(image, original, names, orientation="shelf", pad_frac=0)
            for item_id in match_spine_titles(raw, catalog):
                found.append(Sighting(
                    item_id=item_id, observation_id=obs.id, anchor_id=aid, relation=Relation.inside,
                    detail={"shelf_level": level, "source": "vlm_spine"},
                    bbox=[original.x1, original.y1, original.x2, original.y2], confidence=anchor_conf[aid],
                ))

    outside = [(b, c) for b, c in book_boxes if not any(inside_shelf(b, sh) for sh in shelves.values())]
    for region in merge_book_regions([b for b, _ in outside]):
        region = with_depth(region, depth)
        if any(inside_shelf(region, sh) for sh in shelves.values()):
            continue
        raw = read_book_spines(image, scale_box(region, to_orig), names, orientation="stack")
        matched = match_spine_titles(raw, catalog)
        if not matched:
            continue
        # Konum ve olası evet/hayır sorusu bütün yığın için ortaktır.
        conf = max(c for b, c in outside if _overlap(b, region) > 0)
        place = _locate(matched[0], obs, region, anchor_boxes, anchor_by_id, conf, depth, to_orig)
        _ask_vlm(work_img, [(place, region, "stack of books")], anchor_boxes, anchor_by_id)
        if place.relation != Relation.on:
            continue
        for pos, item_id in enumerate(matched, 1):
            detail = {**place.detail, "source": "vlm_spine"}
            if len(matched) >= 2:
                detail.update(stack_position=pos, stack_size=len(matched))
            memberships = [st.id for st in stacks if any(m.item_id == item_id for m in st.members)]
            found.append(Sighting(
                item_id=item_id, observation_id=obs.id, anchor_id=place.anchor_id, relation=place.relation,
                detail=detail, stack_id=memberships[0] if len(memberships) == 1 else None,
                bbox=place.bbox, confidence=place.confidence,
            ))

    counts = Counter(sg.item_id for sg in found)
    return [sg for sg in found if counts[sg.item_id] == 1]


def _ask_vlm(image, uncertain, anchor_boxes, anchor_by_id) -> None:
    """Vision boşaltıldıktan sonra belirsiz ve örtüşen nesneleri yerel VLM'e sor."""
    todo = []
    for sg, box, item_prompt in uncertain:
        if sg.relation in (Relation.on, Relation.inside):
            continue
        for aid, abox in sorted(anchor_boxes.items(), key=lambda kv: -_overlap(box, kv[1])):
            a = anchor_by_id[aid]
            if not a.shelf_levels and vlm_candidate(box, abox):
                todo.append((sg, box, item_prompt, aid, prompt_list(a.detector_prompt)[0]))
                break
    for sg, box, item_prompt, aid, anchor_prompt in todo:
        answer = ask_on(image, box, item_prompt, anchor_prompt)
        log.warning("VLM: %s / %s -> %s", item_prompt, anchor_prompt, answer)
        if answer:
            sg.anchor_id, sg.relation = aid, Relation.on
            sg.detail = {**sg.detail, "source": "vlm"}
            sg.confidence = float(sg.confidence) * 0.8


def _overlap(a, b) -> float:
    return x_overlap(a, b) * y_overlap(a, b) / max(a.w * a.h, 1e-6)


def _locate(item_id, obs, box, anchor_boxes, anchor_by_id, confidence, depth=None, to_orig: float = 1.0) -> Sighting:
    """Geometri `box` (işlenen görüntü koordinatı) ile; kaydedilen bbox `to_orig` ile orijinal görüntüye çevrilir."""
    detail: dict = {}
    relation, anchor_id = None, None
    shelves = {aid for aid, a in anchor_by_id.items() if a.shelf_levels}
    for aid, abox in anchor_boxes.items():  # önce raf içi
        a = anchor_by_id[aid]
        if a.shelf_levels and inside_shelf(box, abox):
            relation, anchor_id = Relation.inside, aid
            detail["shelf_level"] = shelf_level(box, abox, a.shelf_levels)
            break
    if relation is None:
        found = best_anchor(box, anchor_boxes, depth, shelves)
        if found:
            anchor_id, relation, _ = found
    near = neighbors(box, anchor_boxes, exclude=anchor_id, depth=depth, shelves=shelves)
    if near:
        detail["neighbors"] = [anchor_by_id[i].name for i in near]
    return Sighting(
        item_id=item_id,
        observation_id=obs.id,
        anchor_id=anchor_id,
        relation=relation,
        detail=detail,
        bbox=[box.x1 * to_orig, box.y1 * to_orig, box.x2 * to_orig, box.y2 * to_orig],
        confidence=float(confidence),
    )

"""GPU worker işleri. RQ ile çağrılır: app.worker.pipeline.process_observation(id)."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import replace

from sqlalchemy import select

from ..config import get_settings
from ..db import SessionLocal
from ..gpulock import gpu_lock, unload_ollama_if_loaded
from ..models import Anchor, Item, ItemReference, Observation, Relation, Sighting, Stack
from ..spatial import (
    Box, best_anchor, group_stacks, inside_shelf, merge_book_regions, neighbors, select_anchor_parts,
    shelf_band_boxes, shelf_level, support_chain, vlm_candidate, x_overlap, y_overlap,
)
from ..textmatch import match_spine_titles, prompt_list, tokens
from .matching import assign_greedy, compatible_item_costs, cosine_distance
from .vision import Vision, crop, open_image, resize_for_inference, scale_box, select_shelf_with_fallback, with_depth
from .vlm import ask_on, read_book_spines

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
                dets = vision().detect(work_img, prompt_list(ref.item.detector_prompt))  # eşanlamlılar ayrı istem
                vision().unload_detector()
                best = max(dets, key=lambda d: d.conf).box if dets else None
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
        with gpu_lock():
            try:
                _process(session, obs)
                obs.status = "done"
            except Exception as e:  # iş düşse bile kaydı işaretle
                session.rollback()
                obs.status, obs.error = "failed", repr(e)[:1000]
                raise
            finally:
                session.commit()
                if s.unload_models_after_job:
                    vision().unload()


def _process(session, obs: Observation) -> None:
    """GPU kilidi altında çağrılır (process_observation). Modeller aşama aşama boşaltılır:
    tespit → derinlik → gömme; aynı anda VRAM'de tek model kalır."""
    s = get_settings()
    v = vision()
    image = open_image(obs.image_path)
    # Tespit, derinlik, geometri ve konum doğrulama küçültülmüş görüntüde.
    # DINOv2, kitap sırtları ve kaydedilen bbox orijinal görüntü koordinatlarında (to_orig).
    work_img, scale = resize_for_inference(image, s.max_image_side)
    to_orig = 1.0 / scale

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
    # Ollama'da model duruyorsa (ör. az önceki soru, KEEP_ALIVE=2m) boşalt; yoksa ek istek yok.
    unload_ollama_if_loaded(s.ollama_url)
    # Çeldiriciler (monitör, lamba) eşyalarla AYNI geçişte: monitör "laptop", lamba "microphone" kutusu olmasın.
    # Kullanıcının çapa/eşya istemiyle çakışanlar çeldirici sayılmaz (o istemin tespiti normal kullanılır).
    extra_distractors = {p for raw in s.distractor_prompts for p in prompt_list(raw)} - prompts
    dets = v.detect(work_img, sorted(prompts | extra_distractors))
    # Destek zinciri istemleri AYRI geçişte: aynı sözlükte olurlarsa eşyaların tespitini çalarlar
    # (YOLOE her kutuya tek sınıf verir: şişe "bottle" olunca "water bottle" eşyası bulunamaz).
    support_only = sorted(set(s.support_prompts) - prompts - extra_distractors)
    if support_only:
        dets += v.detect(work_img, support_only)

    # Yakın çekim yedeğini derinlik modelini yüklemeden, YOLOE hâlâ bellekteyken dene.
    anchors_by_prompt: dict[str, list[Anchor]] = defaultdict(list)
    for a in anchors:
        anchors_by_prompt[a.detector_prompt].append(a)
    for prompt, group in anchors_by_prompt.items():
        if len(group) != 1 or not group[0].shelf_levels:
            continue
        shelf_prompts = prompt_list(prompt)
        parts = [d for d in dets if d.prompt in shelf_prompts]
        if not parts:
            continue
        _, alt = select_shelf_with_fallback(v, work_img, shelf_prompts, parts, depth=None)
        if alt:
            # Ortak istemde diğer çapa veya eşyanın adaylarını koru.
            if all(prompt_owners[p] == 1 for p in shelf_prompts):
                dets = [d for d in dets if d.prompt not in shelf_prompts]
            dets.extend(alt)
    v.unload_detector()
    log.warning(
        "gözlem %s: %d tespit: %s", obs.id, len(dets),
        ", ".join(f"{d.prompt}({d.conf:.2f})@{[round(c) for c in (d.box.x1, d.box.y1, d.box.x2, d.box.y2)]}" for d in dets),
    )
    depth = v.depth_map(work_img) if dets else None
    v.unload_depth()
    boxes = [with_depth(d.box, depth) for d in dets]

    # 1) Çapaları bul. Aynı sınıftan birden çok çapa varsa gömme ile ayırt et.
    by_prompt: dict[str, list[int]] = defaultdict(list)
    for idx, d in enumerate(dets):
        by_prompt[d.prompt].append(idx)

    def candidates(prompt_text: str) -> list[int]:
        """Bir istem metninin (eşanlamlılarıyla) tespitleri, güvene göre azalan."""
        idx = {i for p in prompt_list(prompt_text) for i in by_prompt.get(p, [])}
        return sorted(idx, key=lambda i: -dets[i].conf)
    anchor_boxes: dict[int, Box] = {}
    anchor_conf = {}
    used: set[int] = set()
    for prompt, group in anchors_by_prompt.items():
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
    anchor_by_id = {a.id: a for a in anchors}

    # 1b) Destek zinciri: masanın üstündeki her şey (klavye, kitap, eşyalar) masanın destek bölgesine eklenir.
    #     Kitaplıkta yapılmaz: raftaki kitaplar "içinde"dir, inside_shelf ele alır.
    #     Çapa sınıfındaki fazladan tespitler (ör. sehpanın "desk" diye ikinci tespiti) ve çeldiriciler
    #     (duvara asılı monitör, lamba) zincire girmez.
    anchor_prompts = {p for a in anchors for p in prompt_list(a.detector_prompt)}
    no_chain = anchor_prompts | extra_distractors
    others = [boxes[i] for i, d in enumerate(dets) if d.prompt not in no_chain]
    for aid, abox in list(anchor_boxes.items()):
        if abox.mask is not None and not anchor_by_id[aid].shelf_levels:
            anchor_boxes[aid] = replace(abox, support=support_chain(abox, others, depth))

    # 2) Eşyaları bul (yığın üyesi kitaplar hariç, onlar 3. adımda).
    sightings: list[Sighting] = []
    uncertain: list[tuple[Sighting, object, str]] = []  # (kayıt, kutu, tespit istemi): VLM'e sorulacaklar
    tracked = sorted((i for i in items if i.id not in stack_item_ids), key=lambda i: i.id)
    item_prompts = {it.id: set(prompt_list(it.detector_prompt)) for it in tracked}
    refs = {it.id: [list(r.embedding) for r in it.references if r.embedding is not None] for it in tracked}
    refs = {item_id: embs for item_id, embs in refs.items() if embs}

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
        for item_id, det_idx in assign_greedy(costs, s.match_threshold).items():
            cost = costs[(item_id, det_idx)]
            add_sighting(item_id, det_idx, max(0.0, 1.0 - cost), match_distance=round(cost, 4))

    # 2b) Referansı olmayanlar kalan tespitlerden en güvenlisini alır; yalnızca başka bir referanssız eşyayla
    #     paylaşılmayan istemlerde (paylaşılanda hangisi olduğu bilinemez, rastgele atanmaz).
    no_ref = [it for it in tracked if it.id not in refs]
    owners = Counter(p for it in no_ref for p in item_prompts[it.id])
    for it in no_ref:
        cand = [i for i, d in enumerate(dets) if i not in used and d.prompt in item_prompts[it.id]]
        unique = [i for i in cand if owners[dets[i].prompt] == 1]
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
    for st in stacks:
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

    # 4) Her iki VLM yolu aynı boşaltma sınırından geçer. Bundan sonra Vision çağrılmaz.
    if s.vlm_enabled and anchor_boxes and (uncertain or books):
        v.unload()
        _ask_vlm(work_img, uncertain, anchor_boxes, anchor_by_id)
        known = {sg.item_id for sg in sightings if sg.relation is not None}
        catalog = [(it.id, [it.name, *it.aliases]) for it in books if it.id not in known]
        if catalog:
            book_boxes = [(boxes[i], d.conf) for i, d in enumerate(dets) if d.prompt in ("book", "books")]
            sightings.extend(_read_book_spines(
                image, work_img, obs, catalog, stacks, book_boxes, anchor_boxes, anchor_by_id, anchor_conf, depth, to_orig,
            ))
    # Konumu bulunamayan tespitler kaydedilmez: "son görüldü" bilgisini "konumu belirsiz" ile ezerlerdi.
    # (CLAUDE.md: yanlış konum, hiç konum olmamasından kötü; belirsiz kayıt da önceki doğru konumu gölgeler.)
    located = [sg for sg in sightings if sg.relation is not None]
    if len(located) < len(sightings):
        log.warning("gözlem %s: konumu belirsiz %d tespit kaydedilmedi", obs.id, len(sightings) - len(located))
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

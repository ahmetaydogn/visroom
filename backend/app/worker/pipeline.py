"""GPU worker işleri. RQ ile çağrılır: app.worker.pipeline.process_observation(id)."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import replace

from PIL import Image
from sqlalchemy import select

from ..config import get_settings
from ..db import SessionLocal
from ..models import Anchor, Item, ItemReference, Observation, Relation, Sighting, Stack
from ..spatial import best_anchor, group_stacks, inside_shelf, neighbors, shelf_level, support_chain
from .matching import assign_greedy, cosine_distance, item_costs
from .vision import Vision, crop, with_depth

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
    with SessionLocal() as session:
        ref = session.get(ItemReference, reference_id)
        image = Image.open(ref.image_path).convert("RGB")
        dets = [d for d in vision().detect(image, [ref.item.detector_prompt])]
        target = crop(image, max(dets, key=lambda d: d.conf).box) if dets else image
        ref.embedding = vision().embed([target])[0]
        session.commit()
    if s.unload_models_after_job:
        vision().unload()


def process_observation(observation_id: int) -> None:
    s = get_settings()
    with SessionLocal() as session:
        obs = session.get(Observation, observation_id)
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
    s = get_settings()
    v = vision()
    image = Image.open(obs.image_path).convert("RGB")

    anchors = session.scalars(select(Anchor).where(Anchor.room_id == obs.room_id)).all()
    items = session.scalars(select(Item)).all()
    stacks = session.scalars(select(Stack)).all()
    stack_item_ids = {m.item_id for st in stacks for m in st.members}

    prompts = {a.detector_prompt for a in anchors} | {i.detector_prompt for i in items}
    if stacks:
        prompts.add("book")
    prompts |= set(s.support_prompts)  # destek zinciri için (eşya olarak kaydedilmez)
    dets = v.detect(image, sorted(prompts))
    log.warning(
        "gözlem %s: %d tespit: %s", obs.id, len(dets),
        ", ".join(f"{d.prompt}({d.conf:.2f})@{[round(c) for c in (d.box.x1, d.box.y1, d.box.x2, d.box.y2)]}" for d in dets),
    )
    depth = v.depth_map(image) if dets else None
    boxes = [with_depth(d.box, depth) for d in dets]

    # 1) Çapaları bul. Aynı sınıftan birden çok çapa varsa gömme ile ayırt et.
    by_prompt: dict[str, list[int]] = defaultdict(list)
    for idx, d in enumerate(dets):
        by_prompt[d.prompt].append(idx)
    anchor_boxes: dict[int, object] = {}
    used: set[int] = set()
    anchors_by_prompt: dict[str, list[Anchor]] = defaultdict(list)
    for a in anchors:
        anchors_by_prompt[a.detector_prompt].append(a)
    for prompt, group in anchors_by_prompt.items():
        cand = sorted(by_prompt.get(prompt, []), key=lambda i: -dets[i].conf)
        if not cand:
            continue
        if len(group) == 1 or any(a.embedding is None for a in group):
            pairs = dict(zip([a.id for a in group], cand))
        else:
            embs = dict(zip(cand, v.embed([crop(image, boxes[i]) for i in cand])))
            costs = {(a.id, i): cosine_distance(list(a.embedding), embs[i]) for a in group for i in cand}
            pairs = assign_greedy(costs, max_cost=1.0)
        for anchor_id, det_idx in pairs.items():
            anchor_boxes[anchor_id] = boxes[det_idx]
            used.add(det_idx)
    anchor_by_id = {a.id: a for a in anchors}

    # 1b) Destek zinciri: masanın üstündeki her şey (klavye, kitap, eşyalar) masanın destek bölgesine eklenir.
    #     Kitaplıkta yapılmaz: raftaki kitaplar "içinde"dir, inside_shelf ele alır.
    #     Çapa sınıfındaki fazladan tespitler (ör. sehpanın "desk" diye ikinci tespiti) zincire girmez.
    anchor_prompts = {a.detector_prompt for a in anchors}
    others = [boxes[i] for i, d in enumerate(dets) if d.prompt not in anchor_prompts]
    for aid, abox in list(anchor_boxes.items()):
        if abox.mask is not None and not anchor_by_id[aid].shelf_levels:
            anchor_boxes[aid] = replace(abox, support=support_chain(abox, others, depth))

    # 2) Eşyaları bul (yığın üyesi kitaplar hariç, onlar 3. adımda).
    sightings: list[Sighting] = []
    tracked = [i for i in items if i.id not in stack_item_ids]
    for prompt in {i.detector_prompt for i in tracked}:
        cand = [i for i in by_prompt.get(prompt, []) if i not in used]
        if not cand:
            continue
        group = [i for i in tracked if i.detector_prompt == prompt]
        refs = {
            it.id: [list(r.embedding) for r in it.references if r.embedding is not None] for it in group
        }
        if any(refs.values()):
            embs = dict(zip(cand, v.embed([crop(image, boxes[i]) for i in cand])))
            matches = assign_greedy(item_costs(embs, refs), s.match_threshold)
            conf = {it: 1.0 - item_costs({d: embs[d]}, {it: refs[it]})[(it, d)] for it, d in matches.items()}
        elif len(group) == 1:  # referans yok ama bu sınıftan tek eşya kayıtlı
            best = max(cand, key=lambda i: dets[i].conf)
            matches, conf = {group[0].id: best}, {group[0].id: dets[best].conf * 0.7}
        else:
            continue
        for item_id, det_idx in matches.items():
            used.add(det_idx)
            sightings.append(
                _locate(item_id, obs, boxes[det_idx], anchor_boxes, anchor_by_id, conf[item_id], depth)
            )

    # 3) Kitap yığınları: kayıtlı yığının kitap sayısına en yakın tespit edilen yığını eşle.
    #    (2. aşamada bunun yerine sırt yazısı OCR'ı gelecek.)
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
            sg = _locate(member.item_id, obs, boxes[det_idx], anchor_boxes, anchor_by_id, dets[det_idx].conf, depth)
            sg.stack_id = st.id
            sg.detail = {**sg.detail, "stack_position": member.position, "stack_size": size}
            sightings.append(sg)

    session.add_all(sightings)


def _locate(item_id, obs, box, anchor_boxes, anchor_by_id, confidence, depth=None) -> Sighting:
    detail: dict = {}
    relation, anchor_id = None, None
    for aid, abox in anchor_boxes.items():  # önce raf içi
        a = anchor_by_id[aid]
        if a.shelf_levels and inside_shelf(box, abox):
            relation, anchor_id = Relation.inside, aid
            detail["shelf_level"] = shelf_level(box, abox, a.shelf_levels)
            break
    if relation is None:
        shelves = {aid for aid, a in anchor_by_id.items() if a.shelf_levels}
        found = best_anchor(box, anchor_boxes, depth, shelves)
        if found:
            anchor_id, relation, _ = found
    near = neighbors(box, anchor_boxes, exclude=anchor_id, depth=depth)
    if near:
        detail["neighbors"] = [anchor_by_id[i].name for i in near]
    return Sighting(
        item_id=item_id,
        observation_id=obs.id,
        anchor_id=anchor_id,
        relation=relation,
        detail=detail,
        bbox=[box.x1, box.y1, box.x2, box.y2],
        confidence=float(confidence),
    )

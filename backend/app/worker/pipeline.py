"""GPU worker işleri. RQ ile çağrılır: app.worker.pipeline.process_observation(id)."""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from dataclasses import replace

from PIL import Image
from sqlalchemy import select

from ..config import get_settings
from ..db import SessionLocal
from ..gpulock import gpu_lock, unload_ollama_if_loaded
from ..models import Anchor, Item, ItemReference, Observation, Relation, Sighting, Stack
from ..spatial import (
    best_anchor, group_stacks, inside_shelf, merge_parts_indices, neighbors, shelf_level, support_chain,
    vlm_candidate, x_overlap, y_overlap,
)
from ..textmatch import prompt_list
from .matching import assign_greedy, compatible_item_costs, cosine_distance
from .vision import Vision, crop, resize_for_inference, scale_box, with_depth
from .vlm import ask_on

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
                image = Image.open(ref.image_path).convert("RGB")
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
    image = Image.open(obs.image_path).convert("RGB")
    # Tespit, derinlik, geometri ve VLM küçültülmüş görüntüde (48 MP fotoğrafta 40 sn -> birkaç sn).
    # DINOv2 kırpmaları ve DB'ye yazılan bbox orijinal görüntü koordinatlarında (to_orig).
    work_img, scale = resize_for_inference(image, s.max_image_side)
    to_orig = 1.0 / scale

    anchors = session.scalars(select(Anchor).where(Anchor.room_id == obs.room_id)).all()
    items = session.scalars(select(Item)).all()
    stacks = session.scalars(select(Stack)).all()
    stack_item_ids = {m.item_id for st in stacks for m in st.members}

    # Her çapa/eşya virgülle birden çok istem taşıyabilir ("bottle, plastic bottle").
    prompts = {p for x in [*anchors, *items] for p in prompt_list(x.detector_prompt)}
    if stacks:
        prompts.add("book")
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
    v.unload_detector()  # iki geçiş de bitti; bu fotoğrafta YOLOE'ye tekrar gerek yok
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
    anchor_boxes: dict[int, object] = {}
    used: set[int] = set()
    anchors_by_prompt: dict[str, list[Anchor]] = defaultdict(list)
    for a in anchors:
        anchors_by_prompt[a.detector_prompt].append(a)
    for prompt, group in anchors_by_prompt.items():
        cand = candidates(prompt)
        if not cand:
            continue
        if len(group) == 1:
            # Tek çapa: örtüşen parçalarını birleştir (YOLOE büyük masayı parça parça verebilir).
            # Yalnızca gerçekten birleşen parçalar "kullanıldı" sayılır: örtüşüp düzlem şartından kalanlar
            # (masanın arkasıyla sehpayı kapsayan tespit) başka bir eşyaya/çapaya aday kalır.
            parts = [boxes[i] for i in cand[1:]]
            merged, taken = merge_parts_indices(boxes[cand[0]], parts, depth)
            if taken:
                boxes[cand[0]] = with_depth(merged, depth)
                used.update(cand[1:][j] for j in taken)
            pairs = {group[0].id: cand[0]}
        elif any(a.embedding is None for a in group):
            pairs = dict(zip([a.id for a in group], cand))
        else:
            embs = dict(zip(cand, v.embed([crop(image, scale_box(boxes[i], to_orig)) for i in cand])))
            costs = {(a.id, i): cosine_distance(list(a.embedding), embs[i]) for a in group for i in cand}
            pairs = assign_greedy(costs, max_cost=1.0)
        for anchor_id, det_idx in pairs.items():
            anchor_boxes[anchor_id] = boxes[det_idx]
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
            sg = _locate(
                member.item_id, obs, boxes[det_idx], anchor_boxes, anchor_by_id, dets[det_idx].conf, depth, to_orig
            )
            sg.stack_id = st.id
            sg.detail = {**sg.detail, "stack_position": member.position, "stack_size": size}
            sightings.append(sg)

    _ask_vlm(work_img, uncertain, anchor_boxes, anchor_by_id)  # kutular work_img koordinatında
    # Konumu bulunamayan tespitler kaydedilmez: "son görüldü" bilgisini "konumu belirsiz" ile ezerlerdi.
    # (CLAUDE.md: yanlış konum, hiç konum olmamasından kötü; belirsiz kayıt da önceki doğru konumu gölgeler.)
    located = [sg for sg in sightings if sg.relation is not None]
    if len(located) < len(sightings):
        log.warning("gözlem %s: konumu belirsiz %d tespit kaydedilmedi", obs.id, len(sightings) - len(located))
    session.add_all(located)


def _ask_vlm(image, uncertain, anchor_boxes, anchor_by_id) -> None:
    """Geometri 'üstünde' demediyse ve eşya bir çapayla 2B'de örtüşüyorsa yerel VLM'e sor.
    Önce bu worker'ın GPU modelleri boşaltılır: VLM (Ollama) ile aynı anda 8 GB'a sığmasınlar."""
    s = get_settings()
    todo = []
    for sg, box, item_prompt in uncertain:
        if sg.relation in (Relation.on, Relation.inside):
            continue
        for aid, abox in sorted(anchor_boxes.items(), key=lambda kv: -_overlap(box, kv[1])):
            a = anchor_by_id[aid]
            if not a.shelf_levels and vlm_candidate(box, abox):
                todo.append((sg, box, item_prompt, aid, prompt_list(a.detector_prompt)[0]))
                break
    if not todo or not s.vlm_enabled:
        return
    vision().unload()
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

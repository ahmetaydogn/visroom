"""Konum kurallarını etiketli fotoğraflarla ölç. Veritabanına YAZMAZ; pipeline'ın adımlarını izler:
tespit (YOLOE) -> derinlik -> çapa seçimi -> destek zinciri -> ilişki.

Kullanım (worker konteynerinde, GPU ile):
    docker compose exec -w /root/.cache/weights worker python -m app.degerlendir /data/masalar [--vlm]

Klasörde beklenen.json olmalı: {"foto.webp": {"tablet": "on", "shoe": "not_on", ...}, ...}
Her eşya için en güvenli tespit değerlendirilir (pipeline da eşya başına tek tespit kaydeder).
Çıktı: fotoğraf başına tablo, toplam doğruluk ve klasöre <foto>_sonuc.jpg görselleri.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import get_settings
from .models import Relation
from .textmatch import prompt_list
from .spatial import best_anchor, merge_parts_indices, support_chain, surface_mask, vlm_candidate
from .worker.vision import Vision, resize_for_inference, with_depth
from .worker.vlm import ask_on

ANCHOR_PROMPTS = ["desk", "table"]  # en güvenlisi çapa olur
OTHER_ANCHORS = ["chair", "bed", "shelf"]  # tespit edilsin ama zincire girmesin (pipeline'daki gibi)


def _font(size: int):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def evaluate(folder: Path, use_vlm: bool = False) -> None:
    s = get_settings()
    labels = json.loads((folder / "beklenen.json").read_text(encoding="utf-8"))
    names = labels.get("_esyalar", {})
    items = sorted(names) if names else sorted({k for v in labels.values() if isinstance(v, dict) for k in v})
    # "_istemler": eşya -> eşanlamlı istemler ("water bottle": "bottle, plastic bottle"). Yoksa eşyanın adı.
    syn = {k: prompt_list(labels.get("_istemler", {}).get(k, k)) for k in items}
    item_prompts = sorted({p for ps in syn.values() for p in ps})
    prompts = sorted(set(ANCHOR_PROMPTS + OTHER_ANCHORS + item_prompts))
    # Çeldiriciler (monitör, lamba) eşyalarla aynı geçişte; çapa/eşya istemiyle çakışan çeldirici sayılmaz.
    distractors = sorted(set(s.distractor_prompts) - set(prompts))
    support_only = sorted(set(s.support_prompts) - set(prompts) - set(distractors))  # ayrı geçiş: eşyaları çalmasın
    no_chain = ANCHOR_PROMPTS + OTHER_ANCHORS + distractors  # tespit edilsin ama destek zincirine girmesin
    v = Vision()
    t_start = time.perf_counter()

    total = correct = missed = unexpected = 0
    rows_out = []
    all_prompts: list[str] = []  # tüm tespitlerin istemleri (çeldirici sayımı için)
    vlm_queue = []  # (satır indeksi ya da None, foto, kutu, eşya istemi): geometri "üstünde" demedi + masayla örtüşüyor
    images = {}
    for photo, expected in labels.items():
        if photo.startswith("_"):
            continue
        # Uzun kenar max_image_side'ı geçmiyorsa görüntü aynen kalır (ölçek 1.0); dev fotoğraflar küçülür.
        # Tüm geometri, VLM ve çizim bu görüntünün koordinatlarında.
        img, _ = resize_for_inference(Image.open(folder / photo).convert("RGB"), s.max_image_side)
        images[photo] = img
        dets = v.detect(img, prompts + distractors) + v.detect(img, support_only)
        all_prompts += [d.prompt for d in dets]
        depth = v.depth_map(img) if dets else None
        boxes = [with_depth(d.box, depth) for d in dets]

        anchor_idx = [i for i, d in enumerate(dets) if d.prompt in ANCHOR_PROMPTS]
        desk_i = max(anchor_idx, key=lambda i: dets[i].conf) if anchor_idx else None
        desk = None
        merged_note = ""
        if desk_i is not None:
            others = [boxes[i] for i, d in enumerate(dets) if d.prompt not in no_chain]
            # (eşyalar da destek olabilir: kalemlik defterin, defter masanın üstünde)
            desk = boxes[desk_i]
            parts = [boxes[i] for i in anchor_idx if i != desk_i]
            merged, taken = merge_parts_indices(desk, parts, depth)
            if taken:
                desk = with_depth(merged, depth)
                merged_note = f"  ({1 + len(taken)} parçadan birleştirildi)"
            if desk.mask is not None:
                desk = replace(desk, support=support_chain(desk, others, depth))

        print(f"\n=== {photo}  çapa: "
              + (f"{dets[desk_i].prompt} {dets[desk_i].conf:.2f}" if desk_i is not None else "YOK") + merged_note)
        verdicts = {}
        for prompt in sorted(set(items) | set(expected)):
            cand = [i for i, d in enumerate(dets) if d.prompt in syn.get(prompt, [prompt])]
            exp = expected.get(prompt)
            if not cand:
                if exp:
                    missed += 1
                    print(f"  {names.get(prompt, prompt):16} bulunamadı                 beklenen {exp}")
                continue
            i = max(cand, key=lambda i: dets[i].conf)
            found = best_anchor(boxes[i], {0: desk}, depth) if desk is not None else None
            rel = found[1].value if found else None
            got = "on" if rel == Relation.on.value else "not_on"
            verdicts[i] = got
            mark = ""
            row = None
            if exp:
                total += 1
                ok = got == exp
                correct += ok
                mark = "✓" if ok else "✗"
                rows_out.append([photo, prompt, exp, got, ok])
                row = len(rows_out) - 1
            else:
                unexpected += 1  # bu fotoğrafta etiketi olmayan eşya tespit edildi: olası yanlış pozitif
            if got != "on" and desk is not None and vlm_candidate(boxes[i], desk):
                vlm_queue.append((row, photo, boxes[i], syn.get(prompt, [prompt])[0]))
                mark += " (VLM'e sorulacak)"
            print(f"  {names.get(prompt, prompt):16} {dets[i].conf:.2f}  ilişki {str(rel):8} beklenen {exp or '-':7} {mark}")
        _draw(folder / f"{Path(photo).stem}_sonuc.jpg", img, dets, boxes, desk, depth, verdicts, names)

    print(f"\n### Konum doğruluğu (geometri): {correct}/{total} ({100 * correct / max(total, 1):.0f}%)"
          f"  |  tespit edilemeyen: {missed}  |  beklenmeyen / olası YP: {unexpected}  |  VLM adayı: {len(vlm_queue)}")
    if distractors:
        found = Counter(d for d in all_prompts if d in distractors)
        print(f"    çeldirici tespitleri (eşya sayılmadı): {dict(found.most_common()) or 0}")
    if use_vlm and vlm_queue:
        v.unload()  # pipeline'daki gibi: GPU modelleri boşalt, sonra VLM
        print("\n--- VLM (geometri belirsiz) ---")
        t_total = 0.0
        for row, photo, box, item in vlm_queue:
            t0 = time.perf_counter()
            ans = ask_on(images[photo], box, item, "desk")
            t_total += time.perf_counter() - t0
            note = ""
            if row is not None:
                r = rows_out[row]
                if ans:
                    r[3] = "on"
                r[4] = r[3] == r[2]
                note = f"beklenen {r[2]} -> {'✓' if r[4] else '✗'}"
            print(f"  {photo}: {item:16} VLM {ans!s:5} {time.perf_counter() - t0:4.1f} sn  {note}")
        c2 = sum(r[4] for r in rows_out)
        print(f"\n### Konum doğruluğu (geometri + VLM): {c2}/{total} ({100 * c2 / max(total, 1):.0f}%)"
              f"  |  {len(vlm_queue)} VLM çağrısı, ortalama {t_total / len(vlm_queue):.1f} sn")
    wrong = [r for r in rows_out if not r[4]]
    if wrong:
        print("Yanlışlar:")
        for photo, prompt, exp, got, _ in wrong:  # noqa: B007
            print(f"  {photo}: {names.get(prompt, prompt)} beklenen {exp}, bulunan {got}")
    print(f"\n### Toplam süre: {time.perf_counter() - t_start:.1f} sn")


def _draw(path, img, dets, boxes, desk, depth, verdicts, names) -> None:
    out = np.asarray(img).copy()
    if desk is not None and desk.mask is not None:
        surface = surface_mask(desk, depth)[0]
        if desk.support is not None:
            extra = desk.support & ~surface
            out[extra] = (0.5 * out[extra] + 0.5 * np.array([255, 230, 0])).astype(np.uint8)
        out[surface] = (0.55 * out[surface] + 0.45 * np.array([255, 120, 0])).astype(np.uint8)
    pil = Image.fromarray(out)
    d = ImageDraw.Draw(pil)
    font = _font(max(16, img.size[0] // 70))
    for i, got in verdicts.items():
        b = boxes[i]
        color = "lime" if got == "on" else "red"
        d.rectangle([b.x1, b.y1, b.x2, b.y2], outline=color, width=4)
        label = f"{names.get(dets[i].prompt, dets[i].prompt)} {dets[i].conf:.2f}"
        tw = d.textlength(label, font=font)
        d.rectangle([b.x1, b.y1, b.x1 + tw + 8, b.y1 + font.size + 6], fill=color)
        d.text((b.x1 + 4, b.y1 + 2), label, fill="black", font=font)
    pil.save(path, quality=85)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    evaluate(Path(args[0] if args else "/data/masalar"), use_vlm="--vlm" in sys.argv)

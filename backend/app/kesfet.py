"""Keşif taraması: beklenen.json'u OLMAYAN büyük fotoğraf klasörlerini veritabanına yazmadan hızlıca tara.

Her fotoğrafta degerlendir.py ile aynı adımlar: YOLOE tespit (eşyalar + çapalar, destek istemleri ayrı geçişte)
-> derinlik -> masa parçalarını birleştirme (merge_parts_indices) -> destek zinciri -> best_anchor -> vlm_candidate.

Kullanım (worker konteynerinde, GPU ile; Git Bash'te başa MSYS_NO_PATHCONV=1):
    docker compose exec -w /root/.cache/weights worker python -m app.kesfet /data/daginik_masalar [--limit 10] [--vlm] [--ciz-hepsi]

Çıktılar (taranan klasörün içine):
    kesif_ozet.json        özet + tüm fotoğraf kayıtları
    beklenen_taslak.json   en öğretici `limit` fotoğraf için TASLAK etiketler (gözden geçirilmeden beklenen.json yapılmaz)
    kesif_gorsel/<ad>_kesif.jpg  seçilen fotoğrafların çizimleri (--ciz-hepsi: hepsi)

Fotoğraflar çıkarımdan önce `max_image_side`'a küçültülür (resize_for_inference); kayıttaki "boyut" orijinal,
"islenen_boyut" küçültülmüş boyuttur, "kutu" orijinal fotoğraf koordinatındadır. Çizimler işlenen boyuttadır.

Saf fonksiyonlar (summarize_scan, pick_informative, build_draft_labels, list_photos, verdict_kind) GPU'suz test edilir.
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path

from .textmatch import prompt_list

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
# Araçların kendi çıktıları (degerlendir *_sonuc.jpg, kesfet *_kesif.jpg) yeniden taranmasın.
OUTPUT_SUFFIXES = ("_sonuc", "_kesif")

ANCHOR_PROMPTS = ["desk", "table"]  # en güvenlisi çapa olur
OTHER_ANCHORS = ["chair", "bed", "shelf", "bookshelf"]  # tespit edilsin ama zincire girmesin

# Eşya anahtarı (beklenen.json'daki gibi İngilizce) -> Türkçe ad.
DEFAULT_ITEMS: dict[str, str] = {
    "laptop": "bilgisayar",
    "headphones": "kulaklık",
    "microphone": "mikrofon",
    "computer mouse": "fare",
    "water bottle": "su şişesi",
    "cup": "kupa",
    "cell phone": "telefon",
    "tablet": "tablet",
    "notebook": "defter",
    "book": "kitap",
    "pen": "kalem",
    "pencil case": "kalemlik",
    "earbuds case": "kulaklık kutusu",
    "game controller": "oyun kumandası",
    "backpack": "sırt çantası",
    "shoe": "ayakkabı",
    "wallet": "cüzdan",
}

# Eşya -> virgülle eşanlamlı istemler (beklenen.json "_istemler" biçimi). Yoksa eşyanın adı.
DEFAULT_SYNONYMS: dict[str, str] = {
    "headphones": "headphones, headset",
    "microphone": "microphone, studio microphone, condenser microphone, desk microphone, boom mic",
    "computer mouse": "computer mouse, mouse",
    "water bottle": "bottle, plastic bottle, water bottle, thermos",
    "cup": "cup, mug, coffee cup",
    "cell phone": "cell phone, smartphone, mobile phone",
    "tablet": "tablet, ipad",
    "notebook": "open notebook, spiral notebook, notebook",
    "pen": "pen, pencil",
    "pencil case": "pencil case, pouch",
    "earbuds case": "earbuds case, earbud, earphone case",
    "game controller": "game controller, gamepad",
}

DRAFT_STATUS = "TASLAK - KULLANICI ONAYI GEREKIR (beklenen.json yapmadan önce gözden geçir)"

# pick_informative puanları: öncelik sırası masa yok > not_on > çoklu VLM adayı > mikrofon > nadir eşya.
SCORE_NO_ANCHOR = 100  # diğer tüm nedenlerin toplamından büyük: masa yoksa hep önde
SCORE_NOT_ON = 10
SCORE_NOT_ON_MAX = 30
SCORE_VLM = 5           # aday başına, yalnızca 2+ aday varsa
SCORE_VLM_MAX = 20
SCORE_MICROPHONE = 15
SCORE_RARE = 8          # nadir eşya başına
RARE_FRACTION = 0.1     # eşya fotoğrafların en çok bu kadarında görüldüyse "nadir"


# ----------------------------------------------------------------------------- saf yardımcılar

def synonyms_for(items: list[str] | dict, synonyms: dict[str, str]) -> dict[str, list[str]]:
    """Eşya -> istem listesi. Eşanlamlı tanımı olmayan eşya kendi adıyla aranır."""
    return {k: prompt_list(synonyms.get(k, k)) for k in items}


def prompt_to_item(syn: dict[str, list[str]]) -> dict[str, str]:
    """İstem -> eşya. Aynı istem iki eşyada geçerse ilk eşya (sıralı) kazanır."""
    out: dict[str, str] = {}
    for item in sorted(syn):
        for p in syn[item]:
            out.setdefault(p, item)
    return out


def list_photos(folder: Path) -> list[Path]:
    """Klasördeki fotoğraflar (alt klasörler ve araç çıktıları hariç), ada göre sıralı."""
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in PHOTO_EXTS and not p.stem.endswith(OUTPUT_SUFFIXES)
    )


def _item_dets(record: dict) -> dict[str, dict]:
    return record.get("esyalar") or {}


def summarize_scan(records: list[dict], items: list[str] | None = None) -> dict:
    """Tarama kayıtlarından özet. `items` verilirse hiç bulunamayan eşyalar da 0 ile listelenir.

    Kayıt biçimi (scan_folder üretir):
      {"foto": ad, "capa": {"istem", "guven", "parca"} | None,
       "esyalar": {eşya: {"istem", "guven", "iliski": "on"|"not_on"|None, "vlm_aday": bool,
                          "vlm": True|False|None, "istem_sayilari": {istem: kutu sayısı}}}}
    """
    n = len(records)
    with_anchor = [r for r in records if r.get("capa")]
    no_anchor = [r["foto"] for r in records if not r.get("capa")]

    stats: dict[str, dict] = {}
    names = list(items or [])
    for r in records:
        for item in _item_dets(r):
            if item not in names:
                names.append(item)
    geo = Counter({"on": 0, "not_on": 0, "masasiz": 0, "vlm_aday": 0})
    vlm = Counter()
    for item in names:
        confs, best_prompt, all_prompts, rel = [], Counter(), Counter(), Counter()
        for r in records:
            d = _item_dets(r).get(item)
            if not d:
                continue
            confs.append(float(d["guven"]))
            best_prompt[d["istem"]] += 1
            all_prompts.update(d.get("istem_sayilari") or {d["istem"]: 1})
            key = d.get("iliski") or "masasiz"
            rel[key] += 1
            geo[key] += 1
            if d.get("vlm_aday"):
                rel["vlm_aday"] += 1
                geo["vlm_aday"] += 1
                if "vlm" in d:
                    vlm[{True: "evet", False: "hayir", None: "belirsiz"}[d["vlm"]]] += 1
        stats[item] = {
            "foto": len(confs),
            "oran": round(len(confs) / n, 3) if n else 0.0,
            "ortalama_guven": round(sum(confs) / len(confs), 3) if confs else None,
            # Fotoğraf başına en güvenli tespiti hangi istem verdi:
            "en_iyi_istem": dict(best_prompt.most_common()),
            # Tüm kutular (aynı fotoğrafta birden çok olabilir) istem bazında:
            "tum_istem_kutulari": dict(all_prompts.most_common()),
            "on": rel["on"],
            "not_on": rel["not_on"],
            "masasiz": rel["masasiz"],
            "vlm_aday": rel["vlm_aday"],
        }
    order = sorted(stats, key=lambda k: (-stats[k]["foto"], k))
    out = {
        "toplam_foto": n,
        "masa_bulunan": len(with_anchor),
        "masa_orani": round(len(with_anchor) / n, 3) if n else 0.0,
        "masa_yok": no_anchor,
        "capa_istemi": dict(Counter(r["capa"]["istem"] for r in with_anchor).most_common()),
        "geometri": dict(geo),
        "esyalar": {k: stats[k] for k in order},
    }
    if vlm:
        out["vlm"] = {"soruldu": sum(vlm.values()), **dict(vlm)}
    return out


def verdict_kind(item_record: dict) -> str:
    """Çizim rengi için eşyanın son kararı: "on" | "not_on" | "vlm" | "masasiz".
    VLM adayıysa VLM cevabı geometriyi geçer (True -> on, False -> not_on); cevap yoksa (sorulmadı ya da
    belirsiz) "vlm" kalır. Aday değilse geometri ("iliski"), masa yoksa "masasiz"."""
    if item_record.get("vlm_aday"):
        ans = item_record.get("vlm")
        if ans is True:
            return "on"
        if ans is False:
            return "not_on"
        return "vlm"
    return item_record.get("iliski") or "masasiz"


def informative_score(record: dict, rare_items: set[str]) -> tuple[int, list[str]]:
    """Bir fotoğrafın ayar/etiketleme için ne kadar öğretici olduğu (yüksek = daha öğretici) ve nedenleri."""
    score, why = 0, []
    dets = _item_dets(record)
    if not record.get("capa"):
        score += SCORE_NO_ANCHOR
        why.append("masa bulunamadı")
    not_on = sorted(k for k, d in dets.items() if d.get("iliski") == "not_on")
    if not_on:
        score += min(SCORE_NOT_ON_MAX, SCORE_NOT_ON * len(not_on))
        why.append("not_on: " + ", ".join(not_on))
    vlm = sorted(k for k, d in dets.items() if d.get("vlm_aday"))
    if len(vlm) >= 2:
        score += min(SCORE_VLM_MAX, SCORE_VLM * len(vlm))
        why.append(f"{len(vlm)} VLM adayı")
    if "microphone" in dets:
        score += SCORE_MICROPHONE
        why.append("mikrofon yakalandı")
    rare = sorted(k for k in dets if k in rare_items and k != "microphone")
    if rare:
        score += SCORE_RARE * len(rare)
        why.append("nadir: " + ", ".join(rare))
    return score, why


def pick_informative(records: list[dict], limit: int = 10) -> list[dict]:
    """En öğretici/zor `limit` fotoğraf: [{"foto", "puan", "nedenler"}], puana göre azalan, eşitlikte ada göre.
    Deterministik: kayıtların sırası sonucu değiştirmez."""
    n = len(records)
    seen = Counter(item for r in records for item in _item_dets(r))
    rare_items = {k for k, c in seen.items() if c <= max(1, int(RARE_FRACTION * n))}
    scored = []
    for r in records:
        score, why = informative_score(r, rare_items)
        scored.append({"foto": r["foto"], "puan": score, "nedenler": why})
    scored.sort(key=lambda x: (-x["puan"], x["foto"]))
    return scored[: max(0, limit)]


def build_draft_labels(
    records: list[dict], selected_photos: list[str], items_tr: dict[str, str], synonyms: dict[str, str]
) -> dict:
    """Seçilen fotoğraflar için degerlendir.py'nin beklenen.json biçiminde TASLAK.
    Etiket = modelin bugünkü tahmini (geometri "on" ya da VLM evet -> "on", yoksa "not_on").
    Masa bulunamayan / VLM adayı olan fotoğraflara "_notlar" altında uyarı yazılır: bunlar elle düzeltilmeli."""
    by_photo = {r["foto"]: r for r in records}
    draft: dict = {"_durum": DRAFT_STATUS}
    used: set[str] = set()
    photos: dict[str, dict] = {}
    notes: dict[str, str] = {}
    for photo in selected_photos:
        r = by_photo.get(photo)
        if r is None:
            continue
        labels, unsure = {}, []
        for item, d in sorted(_item_dets(r).items()):
            on = d.get("iliski") == "on" or d.get("vlm") is True
            labels[item] = "on" if on else "not_on"
            used.add(item)
            if d.get("vlm_aday") and d.get("vlm") is None:
                unsure.append(item)
        photos[photo] = labels
        msg = []
        if not r.get("capa"):
            msg.append("masa bulunamadı: tüm etiketler varsayılan not_on, elle kontrol et")
        if unsure:
            msg.append("geometri belirsiz (VLM adayı): " + ", ".join(unsure))
        if not labels:
            msg.append("hiç eşya bulunamadı: görünen eşyaları elle ekle")
        if msg:
            notes[photo] = "; ".join(msg)
    draft["_esyalar"] = {k: items_tr.get(k, k) for k in sorted(used)}
    draft["_istemler"] = {k: synonyms[k] for k in sorted(used) if k in synonyms}
    if notes:
        draft["_notlar"] = notes
    draft.update(photos)
    return draft


# ----------------------------------------------------------------------------- GPU kısmı (ince)

def scan_folder(folder: Path, limit: int = 10, use_vlm: bool = False, draw_all: bool = False) -> dict:
    from PIL import Image

    from .config import get_settings
    from .gpulock import unload_ollama_if_loaded
    from .models import Relation
    from .spatial import best_anchor, merge_parts_indices, support_chain, vlm_candidate
    from .worker.vision import Vision, resize_for_inference, with_depth

    s = get_settings()

    def load(path: Path):
        """(işlenen görüntü, orijinal boyut, ölçek). Aynı dosya için deterministik: VLM ve çizim de aynı
        küçültülmüş görüntüyü kullanır, kutular (işlenen koordinatta) ona uyar."""
        orig = Image.open(path).convert("RGB")
        work, scale = resize_for_inference(orig, s.max_image_side)
        return work, orig.size, scale

    items = list(DEFAULT_ITEMS)
    syn = synonyms_for(items, DEFAULT_SYNONYMS)
    owner = prompt_to_item(syn)
    prompts = sorted(set(ANCHOR_PROMPTS + OTHER_ANCHORS + list(owner)))
    # Çeldiriciler (monitör, lamba) eşyalarla aynı geçişte; çapa/eşya istemiyle çakışan çeldirici sayılmaz.
    distractors = sorted(set(s.distractor_prompts) - set(prompts))
    support_only = sorted(set(s.support_prompts) - set(prompts) - set(distractors))  # ayrı geçiş: eşyaları çalmasın
    no_chain = set(ANCHOR_PROMPTS + OTHER_ANCHORS + distractors)  # tespit edilsin ama destek zincirine girmesin

    photos = list_photos(folder)
    print(f"{folder}: {len(photos)} fotoğraf, {len(prompts)} istem + {len(distractors)} çeldirici "
          f"+ {len(support_only)} destek istemi")
    records: list[dict] = []
    # foto -> (maskesiz çapa kutusu, {eşya: (istem, güven, maskesiz kutu)}); renk çizimde güncel kayıttan gelir.
    geometry: dict[str, tuple] = {}
    vlm_queue: list[tuple[str, str, object]] = []  # (foto, eşya, kutu)

    unload_ollama_if_loaded(s.ollama_url)  # 8 GB: Ollama'da duran model YOLOE/Depth ile çakışmasın
    v = Vision()
    try:
        for path in photos:
            t0 = time.perf_counter()
            img, orig_size, scale = load(path)
            to_orig = 1.0 / scale
            dets = v.detect(img, prompts + distractors) + v.detect(img, support_only)
            depth = v.depth_map(img) if dets else None
            boxes = [with_depth(d.box, depth) for d in dets]

            anchor_idx = [i for i, d in enumerate(dets) if d.prompt in ANCHOR_PROMPTS]
            desk_i = max(anchor_idx, key=lambda i: dets[i].conf) if anchor_idx else None
            desk, n_parts = None, 0
            if desk_i is not None:
                desk = boxes[desk_i]
                parts = [boxes[i] for i in anchor_idx if i != desk_i]
                merged, taken = merge_parts_indices(desk, parts, depth)
                n_parts = 1 + len(taken)
                if taken:
                    desk = with_depth(merged, depth)
                if desk.mask is not None:
                    others = [boxes[i] for i, d in enumerate(dets) if d.prompt not in no_chain]
                    desk = replace(desk, support=support_chain(desk, others, depth))

            counts: dict[str, Counter] = defaultdict(Counter)
            best: dict[str, int] = {}
            for i, d in enumerate(dets):
                item = owner.get(d.prompt)
                if item is None:
                    continue
                counts[item][d.prompt] += 1
                if item not in best or d.conf > dets[best[item]].conf:
                    best[item] = i

            item_out = {}
            for item, i in sorted(best.items()):
                found = best_anchor(boxes[i], {0: desk}, depth) if desk is not None else None
                raw = found[1].value if found else None
                rel = None if desk is None else ("on" if raw == Relation.on.value else "not_on")
                cand = rel == "not_on" and vlm_candidate(boxes[i], desk)
                b = boxes[i]
                item_out[item] = {
                    "istem": dets[i].prompt,
                    "guven": round(dets[i].conf, 3),
                    # orijinal fotoğraf koordinatı ("boyut" ile tutarlı)
                    "kutu": [round(c * to_orig) for c in (b.x1, b.y1, b.x2, b.y2)],
                    "iliski": rel,
                    "iliski_ham": raw,
                    "vlm_aday": bool(cand),
                    "istem_sayilari": dict(counts[item]),
                }
                if cand:
                    vlm_queue.append((path.name, item, replace(b, mask=None, support=None)))
            others_found = Counter(d.prompt for d in dets if d.prompt in OTHER_ANCHORS)
            rec = {
                "foto": path.name,
                "boyut": list(orig_size),
                "islenen_boyut": list(img.size),
                "capa": ({"istem": dets[desk_i].prompt, "guven": round(dets[desk_i].conf, 3), "parca": n_parts}
                         if desk_i is not None else None),
                "diger_capalar": dict(others_found),
                "celdiriciler": dict(Counter(d.prompt for d in dets if d.prompt in distractors)),
                "destek_kutulari": sum(1 for d in dets if d.prompt in support_only),
                "esyalar": item_out,
                "sure_sn": round(time.perf_counter() - t0, 2),
            }
            records.append(rec)
            # Seçim tarama sonunda belli olur. Çizim için maskesiz kutular yeter: maskeleri
            # 40 fotoğraf boyunca bellekte tutmayalım. Kutular işlenen (küçültülmüş) görüntü koordinatında.
            light = lambda b: replace(b, mask=None, support=None)  # noqa: E731
            geometry[path.name] = (
                light(desk) if desk is not None else None,
                {item: (dets[i].prompt, dets[i].conf, light(boxes[i])) for item, i in best.items()},
            )
            capa = f"{rec['capa']['istem']} {rec['capa']['guven']:.2f}" if rec["capa"] else "YOK"
            summary = ", ".join(f"{k}:{d['iliski'] or '-'}{'?' if d['vlm_aday'] else ''}" for k, d in item_out.items())
            print(f"  {path.name:22} çapa {capa:12} {rec['sure_sn']:5.1f} sn  {summary}", flush=True)
            del dets, boxes, desk, depth
    finally:
        v.unload()

    if use_vlm and vlm_queue:
        from .worker.vlm import ask_on

        print(f"\n--- VLM ({len(vlm_queue)} aday) ---")
        by_photo = {r["foto"]: r for r in records}
        loaded: tuple[str, object] | None = None  # sıra fotoğraf sırasında: aynı fotoğrafı bir kez yükle
        for photo, item, box in vlm_queue:
            t0 = time.perf_counter()
            if loaded is None or loaded[0] != photo:
                loaded = (photo, load(folder / photo)[0])  # kutu işlenen görüntü koordinatında
            img = loaded[1]
            anchor = by_photo[photo]["capa"]["istem"]
            rec_item = by_photo[photo]["esyalar"][item]
            # D5: ilk eşanlamlı değil, bu fotoğrafta gerçekten yakalayan istem ("desk microphone", "ipad").
            ans = ask_on(img, box, rec_item["istem"], anchor)
            rec_item["vlm"] = ans
            print(f"  {photo:22} {item:16} VLM {ans!s:5} {time.perf_counter() - t0:4.1f} sn")

    summary = summarize_scan(records, items)
    picks = pick_informative(records, limit)
    selected = [p["foto"] for p in picks]
    draft = build_draft_labels(records, selected, DEFAULT_ITEMS, DEFAULT_SYNONYMS)

    out_dir = folder / "kesif_gorsel"
    out_dir.mkdir(exist_ok=True)
    by_photo = {r["foto"]: r for r in records}
    for name in (list(geometry) if draw_all else selected):
        desk, found = geometry[name]
        # O10: renk VLM sonrası güncel kayıttan (verdict_kind), tarama anındaki geometriden değil.
        dets_rec = by_photo[name]["esyalar"]
        marks = [(item, verdict_kind(dets_rec[item]), prompt, conf, b) for item, (prompt, conf, b) in found.items()]
        _draw(out_dir / f"{Path(name).stem}_kesif.jpg", load(folder / name)[0], desk, marks)

    report = {
        "klasor": str(folder),
        "tarih": time.strftime("%Y-%m-%d %H:%M"),
        "ayarlar": {"vlm": use_vlm, "limit": limit, "istemler": prompts, "celdiriciler": distractors,
                    "destek_istemleri": support_only,
                    "esanlamlilar": DEFAULT_SYNONYMS},
        "ozet": summary,
        "secilenler": picks,
        "kayitlar": records,
    }
    (folder / "kesif_ozet.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    (folder / "beklenen_taslak.json").write_text(json.dumps(draft, ensure_ascii=False, indent=1), encoding="utf-8")
    _print_summary(summary, picks)
    return report


COLORS = {"on": "lime", "not_on": "red", "vlm": "orange", "masasiz": "gray"}


def _draw(path, img, desk, marks) -> None:
    """Çapa mavi; eşyalar: yeşil üstünde, kırmızı değil, turuncu VLM adayı, gri masasız.
    `marks`: [(eşya, tür, istem, güven, kutu)]."""
    from PIL import ImageDraw

    from .degerlendir import _font

    d = ImageDraw.Draw(img)
    font = _font(max(16, img.size[0] // 70))
    width = max(3, img.size[0] // 400)
    if desk is not None:
        d.rectangle([desk.x1, desk.y1, desk.x2, desk.y2], outline="deepskyblue", width=width + 2)
    for item, kind, prompt, conf, b in marks:
        color = COLORS[kind]
        d.rectangle([b.x1, b.y1, b.x2, b.y2], outline=color, width=width)
        label = f"{DEFAULT_ITEMS.get(item, item)} [{prompt}] {conf:.2f}"
        tw = d.textlength(label, font=font)
        d.rectangle([b.x1, b.y1, b.x1 + tw + 8, b.y1 + font.size + 6], fill=color)
        d.text((b.x1 + 4, b.y1 + 2), label, fill="black", font=font)
    img.save(path, quality=85)


def _print_summary(summary: dict, picks: list[dict]) -> None:
    print(f"\n### Masa bulunan: {summary['masa_bulunan']}/{summary['toplam_foto']} "
          f"({100 * summary['masa_orani']:.0f}%)  çapa istemi: {summary['capa_istemi']}")
    if summary["masa_yok"]:
        print("    masa yok: " + ", ".join(summary["masa_yok"]))
    g = summary["geometri"]
    print(f"### Geometri: on {g['on']}  not_on {g['not_on']}  masasız {g['masasiz']}  VLM adayı {g['vlm_aday']}")
    if "vlm" in summary:
        print(f"### VLM: {summary['vlm']}")
    print("### Eşyalar (foto sayısı, ort. güven, en iyi istem dağılımı):")
    for item, st in summary["esyalar"].items():
        conf = f"{st['ortalama_guven']:.2f}" if st["ortalama_guven"] is not None else "  - "
        print(f"  {item:16} {st['foto']:3}  {conf}  on {st['on']:2} not_on {st['not_on']:2} "
              f"vlm? {st['vlm_aday']:2}  {st['en_iyi_istem']}")
    print("### En öğretici fotoğraflar:")
    for p in picks:
        print(f"  {p['puan']:3}  {p['foto']:22} {'; '.join(p['nedenler'])}")


if __name__ == "__main__":
    args = sys.argv[1:]
    limit = 10
    if "--limit" in args:
        k = args.index("--limit")
        limit = int(args[k + 1])
        del args[k : k + 2]
    pos = [a for a in args if not a.startswith("--")]
    if not pos:
        sys.exit("Kullanım: python -m app.kesfet <klasör> [--limit 10] [--vlm] [--ciz-hepsi]")
    scan_folder(Path(pos[0]), limit=limit, use_vlm="--vlm" in args, draw_all="--ciz-hepsi" in args)

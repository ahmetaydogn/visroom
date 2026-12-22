"""Kişisel eşya ("benim termosum") eşleştirmesini gerçek fotoğraflarla ölç: DINOv2 kosinüs mesafeleri ve en güvenli
MATCH_THRESHOLD. Veritabanına YAZMAZ; tespit, küçültme ve kırpma adımları pipeline.py / embed_reference() ile aynıdır.

Kullanım (worker konteynerinde, GPU ile; Git Bash'te başa MSYS_NO_PATHCONV=1):
    docker compose exec -w /root/.cache/weights worker python -m app.degerlendir_esya /data/benim_esyam/stanley_termos \
        --prompts "thermos, bottle, water bottle" --neg /data/daginik_masalar --neg /data/pc_setup [--no-draw]

Klasör yapısı:
    referans/      eşyanın 1+ yakın fotoğrafı
    pozitif/       eşyanın göründüğü gerçek oda/masa fotoğrafları
    negatif_zor/   (isteğe bağlı) eşyanın OLMADIĞI, benzerlerinin olduğu fotoğraflar
--neg klasörlerine hiçbir şey yazılmaz. Bu araç eşik AYARLAR: içinde veya üst dizinlerinden birinde _DOKUNMA.txt
bulunan dokunulmamış test setleri reddedilir (bkz. CLAUDE.md).

Çıktılar: esya_ozet.json ve esya_gorsel/ (ref_*.jpg kırpmalar, *_esya.jpg pozitifler, neg_*.jpg sert negatifler).
"En yakın kutu" gerçekten eşya olmayabilir (eşya kaçırılıp yanındaki şişe seçilmiş olabilir): esya_gorsel/ gözle
doğrulanmadan önerilen eşik kullanılmamalı.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from .config import get_settings
from .gpulock import unload_ollama_if_loaded
from .kesfet import guard_holdout_dir
from .spatial import SAME_OBJECT_IOU, Box, box_iou
from .textmatch import prompt_list
from .worker import vision as vis_mod
from .worker.matching import cosine_distance

PHOTO_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
OUTPUT_SUFFIXES = ("_sonuc", "_kesif", "_esya")  # araçların kendi çıktıları yeniden ölçülmesin
DEFAULT_THRESHOLDS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
TOP_DANGEROUS = 5


# ----------------------------------------------------------------------------- saf çekirdek

def sweep_thresholds(
    positives: list[float], negatives: list[float], thresholds: list[float] | None = None
) -> list[dict]:
    """Her eşik için karışıklık sayıları. Mesafe <= eşik "eşleşti" demektir (assign_greedy ile aynı sınır).
    Paydası sıfır olan oranlar 0.0 döner."""
    rows = []
    for t in DEFAULT_THRESHOLDS if thresholds is None else thresholds:
        tp = sum(d <= t for d in positives)
        fp = sum(d <= t for d in negatives)
        fn, tn = len(positives) - tp, len(negatives) - fp
        rows.append({
            "esik": t, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "duyarlilik": round(tp / (tp + fn), 3) if positives else 0.0,
            "kesinlik": round(tp / (tp + fp), 3) if tp + fp else 0.0,
            "f1": round(2 * tp / (2 * tp + fp + fn), 3) if tp else 0.0,
        })
    return rows


def _between(lo: float, hi: float | None) -> float:
    """[lo, hi) aralığında bir eşik: orta nokta. 4 haneye yuvarlar, ama yuvarlama aralıktan çıkarırsa yuvarlamaz.
    hi yoksa lo'nun yukarı yuvarlanmışı."""
    if hi is None:
        return max(lo, math.ceil(lo * 1e4) / 1e4)
    mid = (lo + hi) / 2
    for t in (round(mid, 4), mid):
        if lo <= t < hi:
            return t
    return lo


def recommend_threshold(positives: list[float], negatives: list[float]) -> dict:
    """Önerilen eşik. Temiz boşluk varsa orta noktası (0 yanlış pozitif, tüm pozitifler). Örtüşme varsa en yüksek F1
    (eşitlikte daha az yanlış pozitif); yanlış pozitifsiz en iyi eşik de "sifir_fp_esik" olarak ayrıca verilir.
    Pozitif veya negatif hiç yoksa güvenli bir eşik bilinemez: onerilen_esik None."""
    out: dict = {"onerilen_esik": None, "bosluk": None, "ortusme": False, "sifir_fp_esik": None, "sifir_fp_tp": 0}
    if not positives or not negatives:
        missing = "pozitif" if not positives else "negatif"
        return {**out, "aciklama": f"Hiç {missing} mesafe yok: güvenli bir eşik belirlenemez."}

    max_pos, min_neg = max(positives), min(negatives)
    out["bosluk"] = round(min_neg - max_pos, 4)  # negatifse örtüşme miktarı
    safe = [d for d in positives if d < min_neg]
    if safe:
        out["sifir_fp_esik"], out["sifir_fp_tp"] = _between(max(safe), min_neg), len(safe)

    if max_pos < min_neg:
        out["onerilen_esik"] = out["sifir_fp_esik"]
        out["aciklama"] = (
            f"Temiz ayrım: en uzak pozitif {max_pos:.3f}, en yakın negatif {min_neg:.3f}. Orta nokta önerildi "
            f"(0 yanlış pozitif, {len(positives)}/{len(positives)} pozitif)."
        )
        return out

    # En iyi F1 her zaman bir pozitifin mesafesinde başlar: aradaki eşikler tp'yi artırmaz.
    def rank(t: float) -> tuple[float, int, float]:
        tp, fp = sum(d <= t for d in positives), sum(d <= t for d in negatives)
        return -2 * tp / (tp + fp + len(positives)), fp, t

    best = min(set(positives), key=rank)
    out["ortusme"] = True
    out["onerilen_esik"] = _between(best, min((d for d in (*positives, *negatives) if d > best), default=None))
    tp, fp = sum(d <= best for d in positives), sum(d <= best for d in negatives)
    safe_note = (
        f"yanlış pozitifsiz en iyi eşik {out['sifir_fp_esik']:.4g} ({len(safe)}/{len(positives)} pozitif)"
        if safe else "yanlış pozitifsiz hiçbir pozitif yakalanamıyor"
    )
    out["aciklama"] = (
        f"UYARI: dağılımlar örtüşüyor (en uzak pozitif {max_pos:.3f} >= en yakın negatif {min_neg:.3f}). "
        f"En iyi F1 önerildi: {tp}/{len(positives)} pozitif, {fp} yanlış pozitif; {safe_note}."
    )
    return out


def stats_summary(values: list[float]) -> dict | None:
    if not values:
        return None
    return {
        "sayi": len(values),
        "min": round(min(values), 4),
        "ortanca": round(statistics.median(values), 4),
        "maks": round(max(values), 4),
    }


def list_item_photos(folder: Path) -> list[Path]:
    """Klasördeki fotoğraflar (alt klasörler ve araç çıktıları hariç), ada göre sıralı."""
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in PHOTO_EXTS and not p.stem.endswith(OUTPUT_SUFFIXES)
    )


# ----------------------------------------------------------------------------- GPU kısmı (ince)

def _open(path: Path) -> Image.Image:
    opener = getattr(vis_mod, "open_image", None)  # HEIC + EXIF destekli ortak açıcı
    if opener is not None:
        return opener(path)
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")


def evaluate_item(
    folder: Path, prompts: list[str], extra_neg_folders: Sequence[Path] = (), draw: bool = True
) -> dict:
    folder, extra = Path(folder), [Path(p) for p in extra_neg_folders]
    for d in (folder, folder / "referans", folder / "pozitif", folder / "negatif_zor", *extra):
        guard_holdout_dir(d)
    prompts = prompt_list(", ".join(prompts))
    if not prompts:
        raise ValueError("En az bir tespit istemi gerekli")
    # Yanlış yazılmış bir klasör sessizce "0 yanlış pozitif" üretmesin: modeller yüklenmeden dur.
    for d in (folder / "referans", folder / "pozitif", *extra):
        if not d.is_dir():
            raise FileNotFoundError(f"Klasör yok: {d}")
        if not list_item_photos(d):
            raise ValueError(f"Klasörde fotoğraf yok: {d}")

    s = get_settings()
    # Çeldiriciler pipeline'daki gibi aynı geçişte: kutulara verilen sınıfı etkilerler, sonra elenirler.
    distractors = sorted({p for raw in s.distractor_prompts for p in prompt_list(raw)} - set(prompts))
    out_dir = folder / "esya_gorsel"
    if draw:
        out_dir.mkdir(exist_ok=True)
    unreadable: list[str] = []
    ref_embs: list[list[float]] = []

    def load(path: Path) -> Image.Image | None:
        try:
            return _open(path)
        except (OSError, ValueError, RuntimeError) as e:  # bozuk dosya ya da HEIC çözme hatası; raporda görünür
            unreadable.append(str(path))
            print(f"  UYARI: {path} açılamadı, atlandı ({e})", flush=True)
            return None

    def measure(path: Path) -> tuple[dict, Image.Image, list[Box]] | None:
        """Fotoğraftaki eşleşen kutular, referansa yakınlığa göre sıralı: (kayıt, işlenen görüntü, işlenen kutular)."""
        image = load(path)
        if image is None:
            return None
        work, scale = vis_mod.resize_for_inference(image, s.max_image_side)
        found = []
        for d in v.detect(work, sorted({*prompts, *distractors})):
            if d.prompt not in prompts:
                continue
            orig = vis_mod.scale_box(d.box, 1.0 / scale)
            piece = vis_mod.crop(image, orig)
            if piece is not None:
                found.append((d, orig, piece))
        embs = v.embed([piece for _, _, piece in found])
        rows = sorted(
            ((min(cosine_distance(r, e) for r in ref_embs), d, orig) for (d, orig, _), e in zip(found, embs)),
            key=lambda row: row[0],
        )
        rec = {
            "foto": path.name,
            "klasor": str(path.parent),
            "en_yakin": round(rows[0][0], 4) if rows else None,
            "kutular": [
                {
                    "mesafe": dist,  # ham değer: eşik hesabı bitince yuvarlanır
                    "istem": d.prompt,
                    "guven": round(d.conf, 3),
                    "kutu": [round(c) for c in (orig.x1, orig.y1, orig.x2, orig.y2)],  # orijinal koordinat
                }
                for dist, d, orig in rows
            ],
        }
        return rec, work, [d.box for _, d, _ in rows]

    def negatives(photos: list[Path], group: str, draw_group: bool) -> list[dict]:
        records = []
        for path in photos:
            m = measure(path)
            if m is None:
                continue
            rec, work, boxes = m
            records.append(rec)
            near = f"{rec['en_yakin']:.3f}" if boxes else "kutu yok"
            print(f"  {group:12} {path.name:28} en yakın {near}  ({len(boxes)} kutu)", flush=True)
            if draw_group and boxes:
                label = f"{rec['en_yakin']:.2f} EN YAKIN"
                _draw(out_dir / f"neg_{path.stem}.jpg", work, [(boxes[0], label, "orange")])
        return records

    unload_ollama_if_loaded(s.ollama_url)  # 8 GB: Ollama'da duran model YOLOE/DINOv2 ile çakışmasın
    v = vis_mod.Vision()
    t0 = time.perf_counter()
    try:
        refs = []
        for path in list_item_photos(folder / "referans"):
            image = load(path)
            if image is None:
                continue
            # embed_reference() ile aynı: yalnızca eşyanın istemleri, aynı tespit boyutu ve kutu puanı, yoksa tüm
            # görüntü. Farklı kırpılan referans, üretimde geçerli olmayan bir eşik önerirdi.
            work, scale = vis_mod.resize_for_inference(image, s.max_image_side)
            ref_imgsz = min(640, s.detect_imgsz)
            dets = v.detect(work, prompts, imgsz=ref_imgsz)
            if not dets and s.detect_imgsz != ref_imgsz:
                dets = v.detect(work, prompts, imgsz=s.detect_imgsz)
            box = vis_mod.select_reference_box(dets, work.size)
            target = vis_mod.crop(image, vis_mod.scale_box(box, 1.0 / scale)) if box is not None else None
            best = next(d for d in dets if d.box is box) if target is not None else None
            if target is None:
                target = image
            ref_embs.append(v.embed([target])[0])
            refs.append({
                "foto": path.name,
                "istem": best.prompt if best else None,
                "guven": round(best.conf, 3) if best else None,
                "kirpma_boyutu": list(target.size),
            })
            if draw:
                target.save(out_dir / f"ref_{path.stem}.jpg", quality=90)
        if not ref_embs:
            raise ValueError("Hiçbir referans fotoğrafı açılamadı")
        # Referansların birbirine uzaklığı: büyükse biri yanlış kırpılmış olabilir.
        for i, r in enumerate(refs):
            others = [cosine_distance(ref_embs[i], e) for j, e in enumerate(ref_embs) if j != i]
            r["diger_referansa_mesafe"] = round(min(others), 4) if others else None

        pos_records, pos_dists, scene_dists, missed = [], [], [], 0
        for path in list_item_photos(folder / "pozitif"):
            m = measure(path)
            if m is None:
                continue
            rec, work, boxes = m
            pos_records.append(rec)
            if not boxes:
                missed += 1
                print(f"  {'pozitif':12} {path.name:28} KAÇIRILDI (tespit yok)", flush=True)
                continue
            marks = []
            for i, (row, box) in enumerate(zip(rec["kutular"], boxes)):
                if i == 0:
                    row["rol"], color, note = "pozitif", "lime", " EN YAKIN"
                    pos_dists.append(row["mesafe"])
                elif box_iou(box, boxes[0]) >= SAME_OBJECT_IOU:
                    # Çeldirici değil, eşyanın ikinci kutusu: negatif sayılırsa eşik haksız yere düşer.
                    row["rol"], color, note = "ayni_nesne", "orange", " AYNI NESNE"
                else:
                    row["rol"], color, note = "celdirici", "red", ""
                    scene_dists.append(row["mesafe"])
                marks.append((box, f"{row['mesafe']:.2f}{note}", color))
            print(f"  {'pozitif':12} {path.name:28} en yakın {rec['en_yakin']:.3f}  ({len(boxes)} kutu)", flush=True)
            if draw:
                _draw(out_dir / f"{path.stem}_esya.jpg", work, marks[::-1])  # en yakın kutu en üstte

        hard_dir = folder / "negatif_zor"
        hard = negatives(list_item_photos(hard_dir) if hard_dir.is_dir() else [], "negatif_zor", draw)
        external = negatives([p for d in extra for p in list_item_photos(d)], "harici", False)
    finally:
        v.unload()

    groups = {
        "pozitif": pos_dists,
        "sahne_ici_celdirici": scene_dists,
        "negatif_zor": [b["mesafe"] for r in hard for b in r["kutular"]],
        "harici_negatif": [b["mesafe"] for r in external for b in r["kutular"]],
    }
    neg_dists = groups["sahne_ici_celdirici"] + groups["negatif_zor"] + groups["harici_negatif"]

    def most_dangerous(records: list[dict]) -> list[dict]:
        seen = sorted((r for r in records if r["kutular"]), key=lambda r: r["kutular"][0]["mesafe"])
        return [{"foto": r["foto"], "klasor": r["klasor"], "mesafe": r["en_yakin"]} for r in seen[:TOP_DANGEROUS]]

    report = {
        "klasor": str(folder),
        "tarih": time.strftime("%Y-%m-%d %H:%M"),
        "istemler": prompts,
        "celdirici_istemler": distractors,
        "harici_klasorler": [str(p) for p in extra],
        "mevcut_esik": s.match_threshold,
        "referanslar": refs,
        "foto_sayilari": {"pozitif": len(pos_records), "negatif_zor": len(hard), "harici_negatif": len(external)},
        "kacirilan_pozitif": missed,
        "acilamayan": unreadable,
        "mesafe_ozeti": {k: stats_summary(vals) for k, vals in groups.items()},
        "pozitif_mesafeler": [round(d, 4) for d in pos_dists],
        "sahne_ici_celdirici_mesafeler": [round(d, 4) for d in scene_dists],
        "negatif_zor_mesafeler": [round(d, 4) for d in groups["negatif_zor"]],
        "harici_negatif_mesafeler": [round(d, 4) for d in groups["harici_negatif"]],
        "en_tehlikeli_negatif_zor": most_dangerous(hard),
        "en_tehlikeli_harici": most_dangerous(external),
        "esik_taramasi": sweep_thresholds(pos_dists, neg_dists),
        "oneri": recommend_threshold(pos_dists, neg_dists),
        "kayitlar": {"pozitif": pos_records, "negatif_zor": hard, "harici_negatif": external},
        "sure_sn": round(time.perf_counter() - t0, 1),
    }
    for records in report["kayitlar"].values():
        for r in records:
            for b in r["kutular"]:
                b["mesafe"] = round(b["mesafe"], 4)
    (folder / "esya_ozet.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    _print_report(report)
    return report


def _draw(path: Path, img: Image.Image, marks: list[tuple[Box, str, str]]) -> None:
    """`marks`: [(işlenen görüntü koordinatında kutu, etiket, renk)]."""
    from .degerlendir import _font

    img = img.copy()
    d = ImageDraw.Draw(img)
    size = max(16, img.size[0] // 70)
    font = _font(size)
    for b, label, color in marks:
        d.rectangle([b.x1, b.y1, b.x2, b.y2], outline=color, width=max(3, img.size[0] // 400))
        d.rectangle([b.x1, b.y1, b.x1 + d.textlength(label, font=font) + 8, b.y1 + size + 6], fill=color)
        d.text((b.x1 + 4, b.y1 + 2), label, fill="black", font=font)
    img.save(path, quality=85)


def _print_report(r: dict) -> None:
    print(f"\n### Referanslar ({len(r['referanslar'])})")
    for ref in r["referanslar"]:
        det = f"{ref['istem']} {ref['guven']:.2f}" if ref["istem"] else "TESPİT YOK, tüm görüntü"
        other = ref["diger_referansa_mesafe"]
        print(f"  {ref['foto']:28} {det:26} kırpma {ref['kirpma_boyutu'][0]}x{ref['kirpma_boyutu'][1]}"
              + (f"  diğer referansa {other:.3f}" if other is not None else ""))

    n = r["foto_sayilari"]
    print(f"\n### Mesafeler (pozitif {n['pozitif']} foto, {r['kacirilan_pozitif']} tanesinde tespit yok; "
          f"zor negatif {n['negatif_zor']} foto; harici {n['harici_negatif']} foto)")
    print(f"  {'grup':22} {'kutu':>5} {'min':>7} {'ortanca':>8} {'maks':>7}")
    for name, st in r["mesafe_ozeti"].items():
        if st is None:
            print(f"  {name:22} {0:5} {'-':>7} {'-':>8} {'-':>7}")
        else:
            print(f"  {name:22} {st['sayi']:5} {st['min']:7.3f} {st['ortanca']:8.3f} {st['maks']:7.3f}")

    for title, key in (("zor", "en_tehlikeli_negatif_zor"), ("harici", "en_tehlikeli_harici")):
        if r[key]:
            print(f"\n### En tehlikeli {title} negatifler")
            for x in r[key]:
                print(f"  {x['mesafe']:.3f}  {x['klasor']}/{x['foto']}")

    print("\n### Eşik taraması (pozitif: foto başına en yakın kutu; negatif: tüm kutular)")
    print(f"  {'eşik':>5} {'TP':>4} {'FN':>4} {'FP':>4} {'TN':>5} {'duyarlılık':>11} {'kesinlik':>9} {'F1':>6}")
    for row in r["esik_taramasi"]:
        mark = "  <- şu anki" if row["esik"] == r["mevcut_esik"] else ""
        print(f"  {row['esik']:5.2f} {row['tp']:4} {row['fn']:4} {row['fp']:4} {row['tn']:5} "
              f"{row['duyarlilik']:11.2f} {row['kesinlik']:9.2f} {row['f1']:6.2f}{mark}")

    rec = r["oneri"]
    t = rec["onerilen_esik"]
    print(f"\n### Önerilen eşik: {f'{t:.4g}' if t is not None else 'YOK'}  (şu anki {r['mevcut_esik']})")
    print(f"  {rec['aciklama']}")
    if r["kacirilan_pozitif"]:
        print(f"  Not: {r['kacirilan_pozitif']} pozitif fotoğrafta YOLOE hiç kutu bulamadı; eşik bunu düzeltmez.")
    if r["acilamayan"]:
        print(f"  UYARI: {len(r['acilamayan'])} fotoğraf açılamadı ve ölçüme girmedi.")
    print("  En yakın kutuların doğru eşya olduğunu esya_gorsel/ klasöründen gözle doğrulayın (--no-draw değilse).")
    print(f"\n### Toplam süre: {r['sure_sn']:.1f} sn")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m app.degerlendir_esya", description="Kişisel eşya eşik ölçümü")
    ap.add_argument("klasor", type=Path, help="referans/ ve pozitif/ içeren klasör")
    ap.add_argument("--prompts", required=True, help='virgülle eşanlamlı istemler: "thermos, bottle"')
    ap.add_argument("--neg", type=Path, action="append", default=[], help="harici negatif klasörü (tekrarlanabilir)")
    ap.add_argument("--no-draw", action="store_true", help="esya_gorsel/ çizimlerini üretme")
    args = ap.parse_args(argv)
    evaluate_item(args.klasor, prompt_list(args.prompts), args.neg, draw=not args.no_draw)


if __name__ == "__main__":
    main()

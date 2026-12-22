"""Raf katı ve yığın sırası ölçümü. Veritabanına yazmaz.

    python -m app.degerlendir_kitaplik /data/kitaplik [--no-draw]

Örnek beklenen.json (kutu, EXIF yönü düzeltilmiş orijinalde x1, y1, x2, y2):
{
  "_katalog": ["Oblomov", "Devlet"],
  "_es_anlamlilar": {"Oblomov": ["Gonçarov Oblomov"]},
  "masa.jpg": {"tur": "yigin", "kutu": [20, 30, 200, 230], "beklenen": ["Devlet", "Oblomov"]},
  "raf.jpg": {"tur": "kitaplik", "raf_sayisi": 3, "raflar": {"1": ["Devlet"]}},
  "negatif.jpg": {"tur": "kitaplik", "raf_sayisi": 4, "raflar": {}}
}
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

from PIL import Image, ImageDraw

from .config import get_settings
from .degerlendir import _font
from .gpulock import gpu_lock, unload_ollama_if_loaded
from .spatial import Box, merge_book_regions, shelf_band_boxes
from .textmatch import match_spine_titles
from .worker.vision import Vision, open_image, resize_for_inference, scale_box, select_shelf_with_fallback
from .worker.vlm import has_vertical_spines, read_book_spines

SHELF_PROMPTS = ["bookshelf", "bookcase", "shelf", "shelving unit"]


def _counts(expected: list[str], predicted: list[str]) -> dict:
    tp = sum((Counter(expected) & Counter(predicted)).values())
    return {"tp": tp, "fp": len(predicted) - tp, "fn": len(expected) - tp}


def score_stack_prediction(expected: list[str], predicted: list[str]) -> dict:
    """Eksik kitaplar göreli sırayı bozmaz. Fazla veya eksik kitap tam eşleşmeyi bozar."""
    counts = _counts(expected, predicted)
    positions = {title: i for i, title in enumerate(expected)}
    ranks = [positions[t] for t in dict.fromkeys(predicted) if t in positions]
    pairs = len(ranks) * (len(ranks) - 1) // 2
    correct = sum(a < b for a, b in combinations(ranks, 2))
    return {
        **counts, "halusinasyon": counts["fp"], "sira_dogru": bool(ranks) and correct == pairs,
        "dogru_cift": correct, "toplam_cift": pairs, "tam_eslesme": expected == predicted,
    }


def score_shelf_prediction(expected: dict, predicted: dict) -> dict:
    """Yanlış raf hem FP hem FN'dir. Raf doğruluğu, tanınan gerçek kitapların doğru kattaki payıdır."""
    expected = {str(k): v for k, v in expected.items()}
    predicted = {str(k): v for k, v in predicted.items()}
    levels = sorted(expected.keys() | predicted.keys(), key=int)
    rows = {k: _counts(expected.get(k, []), predicted.get(k, [])) for k in levels}
    totals = {key: sum(r[key] for r in rows.values()) for key in ("tp", "fp", "fn")}
    titles = _counts([t for books in expected.values() for t in books],
                     [t for books in predicted.values() for t in books])
    return {
        **totals, "raflar": rows, "halusinasyon": titles["fp"],
        "yanlis_raf": titles["tp"] - totals["tp"],
        "raf_dogrulugu": totals["tp"] / titles["tp"] if titles["tp"] else 0.0,
        "tam_eslesme": totals["fp"] == totals["fn"] == 0,
    }


def summarize_book_eval(rows: list[dict]) -> dict:
    """Mikro ortalamalar ve kırpma başına ortalama VLM süresi. Boş payda için 0."""
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    calls = sum(r.get("vlm_cagri", int("vlm_sn" in r)) for r in rows)
    shelves = [r for r in rows if "raf_dogrulugu" in r]
    correct = sum(r["tp"] for r in shelves)
    wrong = sum(r["yanlis_raf"] for r in shelves)
    return {
        "foto_sayisi": len(rows), "tp": tp, "fp": fp, "fn": fn,
        "kesinlik": tp / (tp + fp) if tp + fp else 0.0,
        "duyarlilik": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
        "halusinasyon": sum(r.get("halusinasyon", r["fp"]) for r in rows),
        "raf_dogrulugu": correct / (correct + wrong) if correct + wrong else 0.0,
        "bolge_bulunamadi": sum(r.get("vlm_cagri") == 0 for r in rows),
        "tam_eslesme": sum(r.get("tam_eslesme", False) for r in rows),
        "vlm_cagri": calls,
        "ortalama_vlm_sn": sum(r.get("vlm_sn", 0) for r in rows) / calls if calls else 0.0,
    }


def _regions(v: Vision, path: Path, case: dict) -> list[tuple[int | None, Box]]:
    """Önce konumları çıkar. İkinci aşamaya sadece orijinal koordinatları taşı."""
    shelf = case["tur"] == "kitaplik"
    if "kutu" in case:
        boxes = [Box(*case["kutu"])]
    else:
        work, scale = resize_for_inference(open_image(path), get_settings().max_image_side)
        detections = v.detect(work, SHELF_PROMPTS if shelf else ["book", "books"])
        if not detections:
            return []
        if shelf:
            # Worker gibi derinliksiz: yedek tespit, derinlik modeli yüklenmeden önce seçilir.
            merged, _ = select_shelf_with_fallback(v, work, SHELF_PROMPTS, detections, depth=None)
            boxes = [merged]
        else:
            boxes = merge_book_regions([d.box for d in detections])
        boxes = [scale_box(Box(b.x1, b.y1, b.x2, b.y2), 1 / scale) for b in boxes]
    if shelf:
        return shelf_band_boxes(boxes[0], case["raf_sayisi"])
    return [(None, b) for b in boxes]


def _measure(image: Image.Image, case: dict, regions: list, catalog: list) -> dict:
    shelf = case["tur"] == "kitaplik"
    names = [variants[0] for _, variants in catalog if variants]
    labels = {i: variants[0] for i, variants in catalog if variants}
    readings = []
    for level, box in regions:
        start = time.perf_counter()
        raw = read_book_spines(image, box, names, orientation="shelf" if shelf else "stack",
                               pad_frac=0 if shelf else 0.08)
        matched = match_spine_titles(raw, catalog)
        if shelf and not matched and has_vertical_spines(image, box, pad_frac=0):  # worker'daki ikinci yön
            raw = read_book_spines(image, box, names, orientation="shelf", pad_frac=0, reverse=True)
            matched = match_spine_titles(raw, catalog)
        elapsed = time.perf_counter() - start
        titles = [labels[i] for i in matched]
        readings.append({
            "raf": level, "kutu": [box.x1, box.y1, box.x2, box.y2],
            "okunan": raw, "eslesen": titles, "vlm_sn": elapsed,
        })

    # Worker gibi birden çok bölgede okunan başlığa konum verme.
    counts = Counter(t for r in readings for t in r["eslesen"])
    for r in readings:
        r["kabul"] = [t for t in r["eslesen"] if counts[t] == 1]
    if shelf:
        expected = case["raflar"]
        predicted = {str(r["raf"]): r["kabul"] for r in readings}
        scores = score_shelf_prediction(expected, predicted)
    else:
        expected = case["beklenen"]
        predicted = [t for r in readings for t in r["kabul"]]
        scores = score_stack_prediction(expected, predicted)
    return {
        **scores, "tur": case["tur"], "beklenen": expected, "tahmin": predicted,
        "belirsiz": [t for t, n in counts.items() if n > 1], "bolgeler": readings,
        "vlm_sn": sum(r["vlm_sn"] for r in readings), "vlm_cagri": len(readings),
        # Negatif fotoğrafta bile hiç kırpma yapılmadıysa sırt okuma doğrulanmış sayılmaz.
        "tam_eslesme": bool(readings) and scores["tam_eslesme"],
    }


def _draw(path: Path, image: Image.Image, readings: list[dict]) -> None:
    """Kutuları numaralandır, başlıkları fotoğrafın altında göster."""
    work, scale = resize_for_inference(image, 1600)
    font = _font(18)
    draw = ImageDraw.Draw(work)
    lines = []
    for i, r in enumerate(readings, 1):
        color = "cyan" if i % 2 else "yellow"
        coords = [x * scale for x in r["kutu"]]
        draw.rectangle(coords, outline=color, width=3)
        draw.text(coords[:2], str(i), fill=color, font=font, stroke_width=2, stroke_fill="black")
        label = f"{i}. raf" if r["raf"] else f"{i}. bölge"
        titles = [" ".join(t.split()) for t in r["okunan"]]
        lines.append(f"{label} — " + (" · ".join(titles) or "Okunamadı"))
    if not lines:
        lines.append("Bölge bulunamadı")
    width = max([work.width] + [int(draw.textlength(line, font=font)) + 24 for line in lines])
    result = Image.new("RGB", (width, work.height + len(lines) * 28), "#182032")
    result.paste(work)
    draw = ImageDraw.Draw(result)
    for i, line in enumerate(lines):
        draw.text((10, work.height + i * 28 + 2), line, fill="white", font=font)
    result.save(path, quality=90)


def evaluate(folder: Path, draw: bool = True) -> dict:
    data = json.loads((folder / "beklenen.json").read_text(encoding="utf-8-sig"))
    aliases = data.get("_es_anlamlilar", {})
    catalog = [(i, [name, *aliases.get(name, [])]) for i, name in enumerate(data["_katalog"])]
    cases = {name: case for name, case in data.items() if not name.startswith("_")}
    if not catalog or not cases:
        raise ValueError("Katalog ve en az bir fotoğraf gerekli")
    missing = set()
    for name, case in cases.items():
        if case["tur"] not in ("kitaplik", "yigin"):
            raise ValueError(f"{name} için tür yigin veya kitaplik olmalı")
        if case["tur"] == "kitaplik":
            if case["raf_sayisi"] < 1:
                raise ValueError("levels >= 1 olmalı")
            expected = [t for titles in case["raflar"].values() for t in titles]
        else:
            expected = case["beklenen"]
        missing.update(set(expected) - set(data["_katalog"]))
    if missing:
        print("UYARI — Katalogda bulunmayan beklenen başlıklar: " + ", ".join(sorted(missing)))

    out_dir = folder / "kitaplik_gorsel"
    if draw:
        out_dir.mkdir(exist_ok=True)
    rows = []
    with gpu_lock():
        unload_ollama_if_loaded(get_settings().ollama_url)
        v = Vision()
        # Taramada YOLOE metin önbelleğini koru. VLM başlamadan her iki modeli de boşalt.
        try:
            regions = {name: _regions(v, folder / name, case) for name, case in cases.items()}
        finally:
            v.unload()

        for name, case in cases.items():
            image = open_image(folder / name)
            row = _measure(image, case, regions[name], catalog)
            rows.append({"foto": name, **row})
            status = "Bölge bulunamadı" if not regions[name] else f"{row['vlm_sn']:.2f} sn"
            print(f"{name}  TP {row['tp']}  FP {row['fp']}  FN {row['fn']}  {status}", flush=True)
            if draw:
                _draw(out_dir / f"{Path(name).stem}_kitaplik.jpg", image, row["bolgeler"])

    summary = summarize_book_eval(rows)
    report = {"ozet": summary, "katalogda_olmayan_beklenen": sorted(missing), "kayitlar": rows}
    (folder / "kitaplik_ozet.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Toplam TP {summary['tp']} / FP {summary['fp']} / FN {summary['fn']}  "
          f"kesinlik {summary['kesinlik']:.3f}  duyarlılık {summary['duyarlilik']:.3f}  F1 {summary['f1']:.3f}  "
          f"halüsinasyon {summary['halusinasyon']}  ortalama VLM {summary['ortalama_vlm_sn']:.2f} sn")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Kitaplık raf katı ve yığın sırası ölçümü")
    parser.add_argument("folder", type=Path, help="beklenen.json ve fotoğrafların bulunduğu klasör")
    parser.add_argument("--no-draw", action="store_true", help="Sonuç görsellerini üretme")
    args = parser.parse_args(argv)
    evaluate(args.folder, draw=not args.no_draw)


if __name__ == "__main__":
    main()

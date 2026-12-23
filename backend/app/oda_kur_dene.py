"""Her fotoğrafı ayrı bir oda gibi tara. Taslak veya veritabanı kaydı oluşturma."""

import argparse
import json
from collections import Counter
from pathlib import Path

from PIL import ImageDraw

from .drafts import Suggestion
from .kesfet import guard_holdout_dir, list_photos
from .media import _label_font, open_media_image
from .worker.discovery import detect_photo, local_detector, select_suggestions


def _draw(path: Path, output: Path, suggestions: list[Suggestion]) -> None:
    with open_media_image(path) as image:
        draw = ImageDraw.Draw(image)
        width = max(2, round(max(image.size) / 500))
        font = _label_font(max(12, width * 5))
        for s in suggestions:
            color = "#00dbff" if s.category == "anchor" else "#32f574"
            draw.rectangle(s.bbox, outline=color, width=width)
            label = f"{'+' if s.selected else '-'} {s.name} {s.confidence:.2f}"
            point = s.bbox[:2]
            draw.rectangle(draw.textbbox(point, label, font=font), fill="#102535")
            draw.text(point, label, fill=color, font=font)
        image.save(output, "JPEG", quality=90)


def scan_folder(folder: Path, limit: int | None = None) -> dict:
    guard_holdout_dir(folder)
    if limit is not None and limit < 1:
        raise ValueError("Fotoğraf sınırı en az 1 olmalı.")
    paths = list_photos(folder)[:limit]
    if not paths:
        raise ValueError("Klasörde fotoğraf bulunamadı.")
    output = folder / "oda_kur_gorsel"
    summary = folder / "oda_kur_ozet.json"
    for path in [*paths, output, summary]:
        guard_holdout_dir(path.resolve().parent)
        if path.is_symlink():
            raise ValueError("Bağlantı üzerinden okuma veya yazma yapılamaz.")
    guard_holdout_dir(output)
    output.mkdir(exist_ok=True)
    counts = Counter()
    records = []
    with local_detector() as vision:
        for path in paths:
            photo = detect_photo(vision, path)
            suggestions = select_suggestions([photo])
            counts.update(s.type for s in suggestions)
            records.append({"foto": path.name, "boyut": [photo.width, photo.height],
                            "oneriler": [s.model_dump(mode="json") for s in suggestions]})
            target = output / f"{path.name}.jpg"
            if target.is_symlink():
                raise ValueError("Çıktı dosyası bağlantı olamaz.")
            _draw(path, target, suggestions)
    result = {"tur_sayilari": dict(sorted(counts.items())), "fotograflar": records}
    summary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, metavar="klasör")
    parser.add_argument("--limit", type=int, metavar="N")
    args = parser.parse_args(argv)
    try:
        result = scan_folder(args.folder, args.limit)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"{len(result['fotograflar'])} fotoğraf tarandı. Tür başına öneri sayıları")
    for kind, count in result["tur_sayilari"].items():
        print(f"{kind}: {count}")


if __name__ == "__main__":
    main()

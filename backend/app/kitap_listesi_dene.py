"""Her fotoğrafta kitaplığı bul, raf listesini ve token sayılarını yazdır. Veritabanına yazmaz."""

import argparse
from datetime import datetime, timezone
from pathlib import Path

from .book_candidates import SpineLine
from .cloud_ai import TokenUsage
from .config import get_settings
from .degerlendir_kitaplik import SHELF_PROMPTS
from .kesfet import guard_holdout_dir, list_photos
from .media import open_media_image
from .spatial import Box
from .worker.discovery import local_detector
from .worker.pipeline import read_shelf_bands
from .worker.vision import Vision, resize_for_inference, select_shelf_with_fallback
from .worker.vlm import book_listing_enabled, clean_book_candidates, vlm_budget


def _find_shelf(vision: Vision, path: Path, max_side: int) -> tuple[Box, float, int, float] | None:
    with open_media_image(path) as image:
        work, scale = resize_for_inference(image, max_side)
        detections = vision.detect(work, SHELF_PROMPTS)
        if not detections:
            return None
        box, alt = select_shelf_with_fallback(vision, work, SHELF_PROMPTS, detections)
        return Box(box.x1, box.y1, box.x2, box.y2), max(d.conf for d in alt or detections), work.height, 1 / scale


def evaluate(folder: Path, levels: int, limit: int | None = None) -> None:
    guard_holdout_dir(folder)
    if levels < 1 or (limit is not None and limit < 1):
        raise ValueError("Raf sayısı ve fotoğraf sınırı en az 1 olmalı.")
    paths = list_photos(folder)[:limit]
    if not paths:
        raise ValueError("Klasörde fotoğraf bulunamadı.")
    for path in paths:
        guard_holdout_dir(path.resolve().parent)
        if path.is_symlink():
            raise ValueError("Fotoğraf bağlantı üzerinden okunamaz.")

    s = get_settings()
    if not book_listing_enabled(s) or s.vlm_budget_seconds <= 0:
        raise ValueError("VLM_PROVIDER=openai_compat, VLM_ENABLED=true ve pozitif süre bütçesi gerekli.")

    # Modeli bir kez yükle. Görsel isteklere geçmeden kilidi ve tüm maskeleri bırak.
    with local_detector() as vision:
        shelves = {path: _find_shelf(vision, path, s.max_image_side) for path in paths}

    for path, shelf in shelves.items():
        usage = TokenUsage()
        if shelf is None:
            print(f"{path.name} — kitaplık bulunamadı, 0 token")
            continue
        region, confidence, height, to_orig = shelf
        lines: list[SpineLine] = []
        with open_media_image(path) as image, vlm_budget(s.vlm_budget_seconds):
            read_shelf_bands(image, region, levels, 1, confidence, [], lines,
                             work_height=height, to_orig=to_orig, usage=usage)
            books = clean_book_candidates(lines, datetime.now(timezone.utc), usage=usage)
        print(f"{path.name} — {len(lines)} ham satır, {len(books)} kitap, {sum(b['sure'] for b in books)} emin")
        for book in books:
            level = book["shelf_level"]
            print(" · ".join(filter(None, (
                "Emin" if book["sure"] else "Belirsiz", book["title"], book["author"],
                f"{level}. raf" if level else "Raf katı bilinmiyor",
            ))))
        print(f"Token sayıları (girdi {usage.prompt}, çıktı {usage.completion}, toplam {usage.total})", flush=True)
        if usage.missing:
            print(f"Sağlayıcı {usage.missing} yanıtta tüm token sayılarını bildirmedi.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, metavar="klasör")
    parser.add_argument("--limit", type=int, metavar="N")
    parser.add_argument("--levels", required=True, type=int, metavar="K", help="Kitaplığın raf sayısı")
    args = parser.parse_args(argv)
    try:
        evaluate(args.folder, args.levels, args.limit)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

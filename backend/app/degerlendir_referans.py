"""Referansla iki adımlı aramayı geliştirme fotoğraflarında ölç. VLM_PROVIDER ayarındaki modeli kullanır. Dosya veya veritabanı kaydı oluşturma."""

import argparse
from itertools import zip_longest
from pathlib import Path

from .cloud_ai import TokenUsage
from .config import get_settings
from .degerlendir_esya import list_item_photos
from .kesfet import guard_holdout_dir
from .media import open_media_image
from .textmatch import prompt_list
from .worker.discovery import local_detector
from .worker.pipeline import reference_target
from .worker.vlm import ReferenceSearchError, find_reference, reference_sample, vlm_budget


def evaluate_reference(folder: Path, prompts: list[str], limit: int | None = None) -> None:
    ref_dir, pos_dir, neg_dir = (folder / name for name in ("referans", "pozitif", "negatif_zor"))
    for directory in (folder, ref_dir, pos_dir, neg_dir):
        guard_holdout_dir(directory)
    if not prompts:
        raise ValueError("En az bir tespit istemi gerekli.")
    if limit is not None and limit < 1:
        raise ValueError("Fotoğraf sınırı en az 1 olmalı.")
    refs = reference_sample(list_item_photos(ref_dir))
    positives = list_item_photos(pos_dir)
    negatives = list_item_photos(neg_dir) if neg_dir.is_dir() else []
    if not refs or not positives:
        raise ValueError("referans/ ve pozitif/ klasörlerinde fotoğraf bulunmalı.")
    # Küçük bir toplam sınırla da her iki grubu ölç.
    cases = [path for pair in zip_longest(positives, negatives) for path in pair if path is not None][:limit]
    for path in [*refs, *cases]:
        guard_holdout_dir(path.resolve().parent)
        if path.is_symlink():
            raise ValueError("Fotoğraf bağlantı üzerinden okunamaz.")

    s = get_settings()
    if not s.reference_search_active:
        raise ValueError("VLM_REFERENCE_SEARCH_ENABLED=true ve pozitif süre bütçesi gerekli.")
    with local_detector() as vision:
        crops = [reference_target(vision, open_media_image(path), prompts, s)[0] for path in refs]

    usage = TokenUsage()
    hits = misses = false_positives = true_negatives = failed = 0
    for path in cases:
        with open_media_image(path) as image, vlm_budget(s.vlm_budget_seconds):
            try:
                found = find_reference(image, prompts[0], crops, usage=usage) is not None
            except ReferenceSearchError as exc:
                failed += 1
                print(path.relative_to(folder), "ölçülemedi", exc, flush=True)
                continue
        if path.parent == pos_dir:
            hits += found
            misses += not found
        else:
            false_positives += found
            true_negatives += not found
        print(path.relative_to(folder), "bulundu" if found else "bulunamadı", flush=True)
    print(f"Doğru {hits}, kaçan {misses}, yanlış {false_positives}, doğru ret {true_negatives}")
    if failed:
        print(f"Ölçülemeyen {failed} fotoğraf sonuçlara katılmadı.")
    print(f"Token sayıları (girdi {usage.prompt}, çıktı {usage.completion}, toplam {usage.total})")
    if usage.missing:
        print(f"Sağlayıcı {usage.missing} yanıtta tüm token sayılarını bildirmedi.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, metavar="klasör")
    parser.add_argument("--prompts", required=True, help="Virgülle ayrılmış eşya istemleri")
    parser.add_argument("--limit", type=int, metavar="N", help="Pozitif ve zor negatif toplam fotoğraf sınırı")
    args = parser.parse_args(argv)
    try:
        evaluate_reference(args.folder, prompt_list(args.prompts), args.limit)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

"""Aynı eşyanın içeriği özdeş referanslarını listele ve fazlalıkları sil."""

import argparse

from fastapi import HTTPException

from .config import get_settings
from .db import SessionLocal
from .removal import deduplicate_references


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Silmeden yalnızca fazlalıkları listele")
    args = parser.parse_args(argv)
    with SessionLocal() as db:
        try:
            rows = deduplicate_references(db, get_settings().media_dir, dry_run=args.dry_run)
        except HTTPException as exc:
            message = exc.detail["message"] if isinstance(exc.detail, dict) else exc.detail
            raise SystemExit(message) from None
    action = "silinecek" if args.dry_run else "silindi"
    for item_id, extra, kept in rows:
        print(f"Eşya {item_id} için referans {extra} {action}, referans {kept} korundu.")
    print(f"{len(rows)} fazla referans {action}.")


if __name__ == "__main__":
    main()

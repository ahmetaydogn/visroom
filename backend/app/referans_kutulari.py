"""Kutusu henüz hesaplanmamış referansları yeniden gömme kuyruğuna ekle."""

import argparse

from redis.exceptions import RedisError
from sqlalchemy import select

from .db import SessionLocal
from .jobs import enqueue_references
from .models import ItemReference


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="Kuyruğa eklemeden yalnızca sayıyı yaz")
    args = parser.parse_args(argv)
    with SessionLocal() as session:
        ids = list(session.scalars(
            select(ItemReference.id).where(ItemReference.bbox.is_(None)).order_by(ItemReference.id)
        ))
    print(f"Kutusu boş referans sayısı {len(ids)}")
    if args.dry_run:
        return
    if ids:
        try:
            enqueue_references(ids)
        except (RedisError, OSError):
            raise SystemExit(f"Kuyruğa erişilemedi. 0 referans eklendi, {len(ids)} kaldı.") from None
    print(f"Gömme kuyruğuna {len(ids)} referans eklendi.")


if __name__ == "__main__":
    main()

"""Referansları yalnızca aynı eşya içinde ve dosyanın tam içeriğine göre karşılaştır."""

import hashlib
import logging
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, load_only

from .media import resolve_media_path
from .models import ItemReference

log = logging.getLogger(__name__)


def file_digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def reference_groups(db: Session, item_id: int, media_dir: str | Path, *, lock: bool = False) -> dict[bytes, list[int]]:
    """Her özetin ilk kimliği korunur. Önce gömmesi olan, ardından küçük kimlik gelir."""
    query = (
        select(ItemReference).options(load_only(ItemReference.id, ItemReference.image_path))
        .where(ItemReference.item_id == item_id)
        .order_by(ItemReference.embedding.is_(None), ItemReference.id)
    )
    if lock:
        query = query.with_for_update()
    groups: dict[bytes, list[int]] = {}
    for ref in db.scalars(query):
        ref_id = ref.id
        path = resolve_media_path(ref.image_path, media_dir)
        if path is None:
            log.warning("Referans %s için dosya bulunamadı veya yol geçersiz, karşılaştırılmadı", ref_id)
            continue
        try:
            digest = file_digest(path)
        except OSError:
            log.warning("Referans %s okunamadı, karşılaştırılmadı", ref_id)
            continue
        groups.setdefault(digest, []).append(ref_id)
    return groups

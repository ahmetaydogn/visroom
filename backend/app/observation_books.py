"""Bir taramada raftan okunan kitapları göster ve seçilenleri tek işlemde kaydet."""

from datetime import datetime

from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session, undefer

from .models import Anchor, Item, Observation, Relation, Sighting
from .schemas import BooksIn, BooksOut
from .textmatch import spine_key


def _known_names(db: Session) -> set[str]:
    return {
        spine_key(variant)
        for name, aliases in db.execute(select(Item.name, Item.aliases))
        for variant in (name, *(aliases or []))
    }


def candidates(db: Session, obs: Observation) -> list[dict]:
    if not obs.book_candidates:
        return []
    known = _known_names(db)
    anchors = dict(db.execute(select(Anchor.id, Anchor.name).where(Anchor.room_id == obs.room_id)).all())
    result = []
    for book in obs.book_candidates:
        if book.get("added") or spine_key(book["title"]) in known:
            continue
        anchor = anchors.get(book["anchor_id"])
        row = dict(book, anchor_name=anchor)
        if anchor is None:
            row.update(anchor_id=None, shelf_level=None, bbox=None)
        result.append(row)
    return result


def add_books(db: Session, obs_id: int, body: BooksIn) -> BooksOut:
    # Kilidi bekleyen ikinci onay, ilk onayın hem adlarını hem de tükettiği anahtarları görmeli.
    obs = db.scalar(
        select(Observation).where(Observation.id == obs_id).options(undefer(Observation.book_candidates))
        .with_for_update().execution_options(populate_existing=True)
    )
    if obs is None:
        raise HTTPException(404, "gözlem yok")
    if obs.status != "done":
        raise HTTPException(409, "tarama tamamlanmadı")
    by_key = {book["key"]: book for book in obs.book_candidates or []}
    if any(choice.key not in by_key for choice in body.books):
        raise HTTPException(422, "bilinmeyen kitap anahtarı")

    anchor_ids = {by_key[choice.key]["anchor_id"] for choice in body.books} - {None}
    anchors = set(db.scalars(select(Anchor.id).where(
        Anchor.room_id == obs.room_id, Anchor.id.in_(anchor_ids),
    ).with_for_update(read=True)))
    known = _known_names(db)
    selected = set()
    added = []
    skipped = []
    unlocated = 0
    for choice in body.books:
        book = by_key[choice.key]
        name = spine_key(choice.name)
        if book.get("added") or spine_key(book["title"]) in known or name in known or name in selected:
            skipped.append(choice.name)
            continue
        selected.add(name)
        item = Item(name=choice.name, detector_prompt="book")
        db.add(item)
        added.append(item)
        # Düzeltilmiş adla eklenen kitap özgün OCR başlığıyla yeniden önerilmesin.
        by_key[choice.key] = dict(book, added=True)
        if book["anchor_id"] not in anchors:
            unlocated += 1
            continue
        detail = {"source": "vlm_spine"}
        if book["shelf_level"] is not None:
            detail["shelf_level"] = book["shelf_level"]
        db.add(Sighting(
            item=item, observation_id=obs.id, anchor_id=book["anchor_id"], relation=Relation.inside,
            detail=detail, bbox=book["bbox"], confidence=book["confidence"],
            seen_at=datetime.fromisoformat(book["seen_at"]),
        ))
    if added:
        obs.book_candidates = list(by_key.values())
    db.commit()
    return BooksOut(added=added, skipped=skipped, unlocated=unlocated)

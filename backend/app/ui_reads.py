"""Arayüz listeleri ve sayaçları için veritabanı sorguları."""

from sqlalchemy import func, select
from sqlalchemy.orm import Session, defer, joinedload

from .models import (
    ACTIVE_STATUSES, Anchor, Item, ItemReference, Observation, ObservationSource, Room, Sighting, Stack, StackMember,
)
from .schemas import (
    ItemOut, ItemOverviewOut, ItemSightingOut, ObservationListOut, ObservationSightingOut, PlaceOut, StackListOut,
    StackMemberOut, reference_image_url,
)
from .spatial import describe
from .whereabouts import KNOWN_LOCATION, latest_by_item, place_title, recent_sightings, sighting_evidence_url


def row_counts(db: Session) -> dict[str, int]:
    counts = {
        "rooms": select(func.count(Room.id)), "anchors": select(func.count(Anchor.id)),
        "items": select(func.count(Item.id)), "references": select(func.count(ItemReference.id)),
        "observations": select(func.count(Observation.id)), "sightings": select(func.count(Sighting.id)),
    }
    for status in ACTIVE_STATUSES:
        counts[f"{status}_observations"] = select(func.count(Observation.id)).where(Observation.status == status)
    return db.execute(select(*(q.scalar_subquery().label(name) for name, q in counts.items()))).one()._asdict()


def rooms(db: Session):
    return db.scalars(select(Room).order_by(Room.id)).all()


def anchors(db: Session, room_id: int):
    query = select(Anchor).options(defer(Anchor.embedding)).where(Anchor.room_id == room_id).order_by(Anchor.id)
    return db.scalars(query).all()


def items(db: Session):
    return db.scalars(select(Item).order_by(Item.id)).all()


def items_overview(db: Session) -> list[ItemOverviewOut]:
    latest = latest_by_item(db)
    # Referansları konumlardan ayrı say. İki çoklu ilişkiyi doğrudan birleştirmek sayıları çarpar.
    refs = (
        select(
            ItemReference.item_id, func.min(ItemReference.id).label("first_id"), func.count().label("total"),
            func.count().filter(ItemReference.embedding.is_(None)).label("pending"),
        )
        .group_by(ItemReference.item_id)
        .subquery()
    )
    query = (
        select(Item, refs.c.first_id, refs.c.total, refs.c.pending)
        .outerjoin(refs, refs.c.item_id == Item.id).order_by(Item.id)
    )
    result = []
    for item, first_id, total, pending in db.execute(query):
        last, count = latest.get(item.id, (None, 0))
        result.append(ItemOverviewOut(
            item=ItemOut.model_validate(item), last_seen=PlaceOut.model_validate(last) if last else None,
            sighting_count=count, reference_count=total or 0, pending_reference_count=pending or 0,
            reference_url=reference_image_url(item.id, first_id) if first_id is not None else None,
        ))
    return result


def item_sightings(db: Session, item_id: int, limit: int, offset: int) -> list[ItemSightingOut]:
    return [
        ItemSightingOut(
            sighting_id=s.id, observation_id=s.observation_id, seen_at=s.seen_at, text=place.text,
            title=place.title, relation=s.relation, anchor_id=s.anchor_id, anchor_name=place.anchor_name,
            room_id=place.room_id, room_name=place.room_name, detail=s.detail, confidence=s.confidence,
            source=place.source, evidence_url=place.evidence_url,
        )
        for s, place in recent_sightings(db, item_id, limit, offset)
    ]


def observations(
    db: Session, limit: int, offset: int, room_id: int | None, scans_only: bool,
) -> list[ObservationListOut]:
    # observation_id indeksinden say. Gözlem sayfası dışında kalan kayıtları gruplamaya gerek yok.
    count = select(func.count(Sighting.id)).where(Sighting.observation_id == Observation.id, KNOWN_LOCATION)
    preview = (
        select(Sighting.id)
        .where(Observation.source == ObservationSource.video, Sighting.observation_id == Observation.id,
               KNOWN_LOCATION, Sighting.evidence_path != "")
        .order_by(Sighting.confidence.desc(), Sighting.id).limit(1)
    )
    query = select(Observation, Room.name, count.scalar_subquery(), preview.scalar_subquery()).outerjoin(
        Room, Room.id == Observation.room_id,
    )
    if room_id is not None:
        query = query.where(Observation.room_id == room_id)
    if scans_only:
        query = query.where(Observation.source.in_((ObservationSource.photo, ObservationSource.video)))
    query = query.order_by(Observation.created_at.desc(), Observation.id.desc()).limit(limit).offset(offset)
    return [
        ObservationListOut(
            id=obs.id, room_id=obs.room_id, source=obs.source, status=obs.status, error=obs.error,
            stalled=obs.stalled, retryable=obs.retryable, local_fallback=obs.local_fallback,
            large_local_model=obs.large_local_model,
            created_at=obs.created_at, room_name=room_name, sighting_count=total,
            preview_url=(f"/observations/{obs.id}/image"
                         if obs.source == ObservationSource.photo and obs.image_path
                         else f"/sightings/{preview_id}/evidence" if preview_id is not None else None),
        )
        for obs, room_name, total, preview_id in db.execute(query)
    ]


def observation_sightings(db: Session, obs_id: int) -> list[ObservationSightingOut]:
    """Konumu belirlenemeyen tespitler de tarama sonucunda görünür."""
    query = (
        select(Sighting, Item.name, Anchor.name)
        .join(Item, Item.id == Sighting.item_id).outerjoin(Anchor, Anchor.id == Sighting.anchor_id)
        .where(Sighting.observation_id == obs_id).order_by(Sighting.id)
    )
    return [
        ObservationSightingOut(
            sighting_id=s.id, item_id=s.item_id, item=item_name, anchor_id=s.anchor_id, anchor=anchor_name,
            seen_at=s.seen_at, evidence_url=sighting_evidence_url(s.id, s.evidence_path),
            relation=s.relation, detail=s.detail, text=describe(s.relation, anchor_name, s.detail),
            title=place_title(s.relation, anchor_name, s.detail),
            confidence=round(s.confidence, 3), bbox=[round(v) for v in s.bbox] if s.bbox else None,
        )
        for s, item_name, anchor_name in db.execute(query)
    ]


def stacks(db: Session) -> list[StackListOut]:
    # Stack.members ilişkisinin sırası position, boş yığınlar da listede kalır.
    members = joinedload(Stack.members).joinedload(StackMember.item).load_only(Item.name)
    query = select(Stack).options(members).order_by(Stack.id)
    return [
        StackListOut(id=stack.id, name=stack.name, members=[
            StackMemberOut(item_id=m.item_id, item_name=m.item.name, position=m.position) for m in stack.members
        ])
        for stack in db.scalars(query).unique()
    ]

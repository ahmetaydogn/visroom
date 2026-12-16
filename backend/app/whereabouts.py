"""'Son görüldüğü yer' ve 'en sık görüldüğü yer' sorguları."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from .models import Anchor, Item, Sighting
from .spatial import describe


@dataclass
class Place:
    text: str
    anchor_id: int | None
    seen_at: datetime | None = None
    count: int | None = None


def last_seen(session: Session, item_id: int) -> Place | None:
    s = session.scalars(
        select(Sighting).where(Sighting.item_id == item_id).order_by(Sighting.seen_at.desc()).limit(1)
    ).first()
    if not s:
        return None
    anchor_name = s.anchor.name if s.anchor else None
    return Place(describe(s.relation, anchor_name, s.detail), s.anchor_id, seen_at=s.seen_at)


def most_frequent(session: Session, item_id: int, limit: int = 3) -> list[Place]:
    rows = session.execute(
        select(Sighting.anchor_id, Sighting.relation, Anchor.name, func.count().label("n"), func.max(Sighting.seen_at))
        .outerjoin(Anchor, Anchor.id == Sighting.anchor_id)
        .where(Sighting.item_id == item_id)
        .group_by(Sighting.anchor_id, Sighting.relation, Anchor.name)
        .order_by(func.count().desc())
        .limit(limit)
    ).all()
    return [Place(describe(rel, name), anchor_id, seen_at=last, count=n) for anchor_id, rel, name, n, last in rows]


def fact_sheet(session: Session, item: Item) -> str:
    """LLM'e verilecek olgular. LLM sadece bunlara dayanarak cevap verir."""
    last = last_seen(session, item.id)
    if not last:
        return f"- {item.name}: hiç görülmedi."
    lines = [f"- {item.name}: en son {last.seen_at:%Y-%m-%d %H:%M} tarihinde {last.text}."]
    freq = most_frequent(session, item.id)
    if freq:
        lines.append("  En sık görüldüğü yerler: " + "; ".join(f"{p.text} ({p.count} kez)" for p in freq))
    return "\n".join(lines)

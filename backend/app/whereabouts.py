"""'Son görüldüğü yer' ve 'en sık görüldüğü yer' sorguları."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from .config import get_settings
from .models import Anchor, Item, Sighting
from .spatial import describe


@dataclass
class Place:
    text: str
    anchor_id: int | None
    seen_at: datetime | None = None
    count: int | None = None
    sighting_id: int | None = None
    evidence_path: str | None = None

    @property
    def evidence_url(self) -> str | None:
        if self.sighting_id is None or not self.evidence_path:
            return None
        return f"/sightings/{self.sighting_id}/evidence"


def last_seen(session: Session, item_id: int) -> Place | None:
    """Konumu bilinen en son kayıt. İlişkisi veya çapası olmayan ("konumu belirsiz") kayıtlar önceki
    doğru konumu ezmesin."""
    s = session.scalars(
        select(Sighting)
        .where(Sighting.item_id == item_id, Sighting.relation.is_not(None), Sighting.anchor_id.is_not(None))
        .order_by(Sighting.seen_at.desc(), Sighting.id.desc())
        .limit(1)
    ).first()
    if not s:
        return None
    anchor_name = s.anchor.name if s.anchor else None
    return Place(
        describe(s.relation, anchor_name, s.detail), s.anchor_id, seen_at=s.seen_at,
        sighting_id=s.id, evidence_path=s.evidence_path,
    )


def _shelf_of(detail: dict | None) -> int | None:
    value = (detail or {}).get("shelf_level")
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def most_frequent(session: Session, item_id: int, limit: int = 3) -> list[Place]:
    """En sık görülen yerler: (çapa, ilişki, raf katı) üçlüsüne göre gruplanır; "alttan 1. raf" ile "alttan 3. raf"
    ayrı yerlerdir. Gruplama Python'da: JSON alanından okuma PostgreSQL (JSON) ve SQLite'ta farklı derlenir,
    bir eşyanın kayıt sayısı da küçüktür."""
    rows = session.execute(
        select(Sighting.anchor_id, Sighting.relation, Anchor.name, Sighting.detail, Sighting.seen_at)
        .outerjoin(Anchor, Anchor.id == Sighting.anchor_id)
        .where(Sighting.item_id == item_id, Sighting.relation.is_not(None), Sighting.anchor_id.is_not(None))
    ).all()
    groups: dict[tuple, dict] = {}
    for anchor_id, rel, name, detail, seen_at in rows:
        shelf = _shelf_of(detail)
        g = groups.setdefault((anchor_id, rel, shelf), {"name": name, "n": 0, "last": None})
        g["n"] += 1
        if seen_at is not None and (g["last"] is None or seen_at > g["last"]):
            g["last"] = seen_at
    ranked = sorted(
        groups.items(),
        key=lambda kv: (-kv[1]["n"], -(kv[1]["last"].timestamp() if kv[1]["last"] else 0.0)),
    )[:limit]
    return [
        Place(
            describe(rel, g["name"], {"shelf_level": shelf} if shelf else None),
            anchor_id, seen_at=g["last"], count=g["n"],
        )
        for (anchor_id, rel, shelf), g in ranked
    ]


def local_time(dt: datetime, tz: str | None = None, now: datetime | None = None) -> str:
    """UTC kaydı kullanıcının saatine çevir ve göreli yaz: 'bugün 14:00', 'dün 09:30', '12.12.2026 20:15'."""
    zone = ZoneInfo(tz or get_settings().timezone)
    if dt.tzinfo is None:  # saat dilimsiz gelirse UTC kabul et
        dt = dt.replace(tzinfo=ZoneInfo("UTC"))
    local = dt.astimezone(zone)
    today = (now or datetime.now(zone)).astimezone(zone).date()
    days = (today - local.date()).days
    if days == 0:
        return f"bugün {local:%H:%M}"
    if days == 1:
        return f"dün {local:%H:%M}"
    return f"{local:%d.%m.%Y %H:%M}"


def fact_sheet(session: Session, item: Item, last: Place | None) -> str:
    """LLM'e verilecek olgular için kanıtla aynı son kaydı kullan."""
    if not last:
        return f"- {item.name}: hiç görülmedi."
    lines = [f"- {item.name}: en son {local_time(last.seen_at)} görüldü: {last.text}."]
    freq = most_frequent(session, item.id)
    if freq:
        lines.append("  En sık görüldüğü yerler: " + "; ".join(f"{p.text} ({p.count} kez)" for p in freq))
    return "\n".join(lines)

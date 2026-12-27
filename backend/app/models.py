"""Veri modeli.

Room      : bir oda.
Anchor    : odadaki sabit eşya (çalışma masası, koltuk, kitaplık). Konumlar buna göre anlatılır.
Item      : takip edilen eşya (termos, bir kitap).
ItemReference : eşyanın referans fotoğrafı ve DINOv2 gömmesi; "benim termosum" eşleştirmesi için.
Stack / StackMember : kitap yığını; position 1 = en üstteki.
Observation : yüklenen bir fotoğraf / video karesi / sesli veya elle bildirim.
Sighting  : bir eşyanın bir gözlemde nerede görüldüğü. "Son görüldü" ve "en sık görüldü" buradan.
"""

import enum
from datetime import datetime, timedelta, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import JSON, Boolean, DateTime, Enum, Float, ForeignKey, Integer, String, false
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .config import get_settings
from .db import Base
from .jobs import OBSERVATION_JOB_TIMEOUT

EMBED_DIM = get_settings().embed_dim
STALL_AFTER = {
    "queued": timedelta(hours=6),
    "processing": timedelta(seconds=OBSERVATION_JOB_TIMEOUT, minutes=5),  # RQ süresine 5 dakika pay
}
ACTIVE_STATUSES = frozenset(STALL_AFTER)  # worker bu gözlemlerin dosyasına hâlâ ihtiyaç duyar


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def is_stalled(status: str, created_at: datetime, status_at: datetime | None = None) -> bool:
    """Eski kayıtlarda durum zamanı yoktur. SQLite saat dilimini saklamaz."""
    since = status_at or created_at
    if since.tzinfo is None:
        since = since.replace(tzinfo=timezone.utc)
    return status in ACTIVE_STATUSES and since < utcnow() - STALL_AFTER[status]


class Relation(str, enum.Enum):
    on = "on"            # üstünde
    under = "under"      # altında
    next_to = "next_to"  # yanında
    inside = "inside"    # içinde / rafında
    near = "near"        # yakınında (emin değiliz)


class ObservationSource(str, enum.Enum):
    photo = "photo"
    video = "video"
    voice = "voice"
    manual = "manual"


class Room(Base):
    __tablename__ = "rooms"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120), unique=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    anchors: Mapped[list["Anchor"]] = relationship(back_populates="room")


class Anchor(Base):
    __tablename__ = "anchors"
    id: Mapped[int] = mapped_column(primary_key=True)
    room_id: Mapped[int] = mapped_column(ForeignKey("rooms.id"), index=True)
    name: Mapped[str] = mapped_column(String(120))           # "çalışma masası"
    detector_prompt: Mapped[str] = mapped_column(String(80))  # "desk"
    shelf_levels: Mapped[int | None] = mapped_column(Integer)  # kitaplıksa raf sayısı
    embedding = mapped_column(Vector(EMBED_DIM), nullable=True)  # aynı sınıftan iki eşya varsa ayırt etmek için
    image_path: Mapped[str | None] = mapped_column(String(500))
    bbox: Mapped[list[float] | None] = mapped_column(JSON(none_as_null=True))
    room: Mapped[Room] = relationship(back_populates="anchors")


class Item(Base):
    __tablename__ = "items"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))            # "termosum", "Karamazov Kardeşler"
    detector_prompt: Mapped[str] = mapped_column(String(80))  # "thermos", "book"
    aliases: Mapped[list[str]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    references: Mapped[list["ItemReference"]] = relationship(back_populates="item")


class ItemReference(Base):
    __tablename__ = "item_references"
    id: Mapped[int] = mapped_column(primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id"), index=True)
    image_path: Mapped[str] = mapped_column(String(500))
    embedding = mapped_column(Vector(EMBED_DIM), nullable=True)  # worker doldurur
    bbox: Mapped[list[float] | None] = mapped_column(JSON(none_as_null=True))  # özgün fotoğrafın koordinatları
    item: Mapped[Item] = relationship(back_populates="references")


class Stack(Base):
    __tablename__ = "stacks"
    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(120))
    members: Mapped[list["StackMember"]] = relationship(order_by="StackMember.position")


class StackMember(Base):
    __tablename__ = "stack_members"
    stack_id: Mapped[int] = mapped_column(ForeignKey("stacks.id"), primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id"), primary_key=True)
    position: Mapped[int] = mapped_column(Integer)  # 1 = en üst
    item: Mapped[Item] = relationship()


class Observation(Base):
    __tablename__ = "observations"
    id: Mapped[int] = mapped_column(primary_key=True)
    room_id: Mapped[int | None] = mapped_column(ForeignKey("rooms.id"))
    source: Mapped[ObservationSource] = mapped_column(Enum(ObservationSource))
    image_path: Mapped[str | None] = mapped_column(String(500))
    status: Mapped[str] = mapped_column(String(20), default="queued")  # queued → processing → done/failed
    error: Mapped[str | None] = mapped_column(String(1000))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    status_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), default=utcnow)
    book_candidates: Mapped[list[dict] | None] = mapped_column(JSON(none_as_null=True), deferred=True)
    # Bulut hizmeti yanıt vermediği için yerel modelle mi tarandı?
    local_fallback: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    # Yüklerken "Güçlü yerel model" seçildi: bulut kullanılmaz, tarama `vlm_large_model` ile yapılır.
    large_local_model: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())

    def set_status(self, status: str, error: str | None = None) -> None:
        self.status, self.error, self.status_at = status, error, utcnow()

    @property
    def stalled(self) -> bool:
        return is_stalled(self.status, self.created_at, self.status_at)

    @property
    def can_retry_scan(self) -> bool:
        return self.source in (ObservationSource.photo, ObservationSource.video) and (
            self.status == "failed" or self.stalled
        )

    @property
    def retryable(self) -> bool:
        return bool(self.image_path) and self.can_retry_scan


class Sighting(Base):
    __tablename__ = "sightings"
    id: Mapped[int] = mapped_column(primary_key=True)
    item_id: Mapped[int] = mapped_column(ForeignKey("items.id"), index=True)
    observation_id: Mapped[int] = mapped_column(ForeignKey("observations.id"), index=True)
    anchor_id: Mapped[int | None] = mapped_column(ForeignKey("anchors.id"))
    stack_id: Mapped[int | None] = mapped_column(ForeignKey("stacks.id"))
    relation: Mapped[Relation | None] = mapped_column(Enum(Relation))
    # ek bilgi: {"shelf_level": 1, "stack_position": 4, "stack_size": 4, "neighbors": ["koltuk"]}
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    bbox: Mapped[list[float] | None] = mapped_column(JSON)
    confidence: Mapped[float] = mapped_column(Float, default=1.0)
    seen_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    evidence_path: Mapped[str | None] = mapped_column(String(500), nullable=True)

    item: Mapped[Item] = relationship()
    anchor: Mapped[Anchor | None] = relationship()
    stack: Mapped[Stack | None] = relationship()

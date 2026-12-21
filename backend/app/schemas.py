from datetime import datetime

from pydantic import BaseModel, ConfigDict

from .models import Relation


class RoomIn(BaseModel):
    name: str


class RoomOut(RoomIn):
    model_config = ConfigDict(from_attributes=True)
    id: int


class AnchorIn(BaseModel):
    name: str              # "çalışma masası"
    detector_prompt: str   # "desk" ya da eşanlamlılar: "desk, table"
    shelf_levels: int | None = None


class AnchorOut(AnchorIn):
    model_config = ConfigDict(from_attributes=True)
    id: int
    room_id: int


class ItemOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str
    detector_prompt: str
    aliases: list[str]


def reference_image_url(item_id: int, ref_id: int) -> str:
    return f"/items/{item_id}/references/{ref_id}/image"


class ItemReferenceOut(BaseModel):
    id: int
    item_id: int
    image_url: str
    has_embedding: bool              # False: worker gömmeyi henüz hesaplamadı


class ManualSightingIn(BaseModel):
    room_id: int
    text: str | None = None          # "çalışma masamın üstünde"
    anchor_id: int | None = None
    relation: Relation | None = None  # on / under / next_to / inside / near; başka metin 422 döner
    shelf_level: int | None = None


class StackIn(BaseModel):
    name: str
    titles: list[str]                # üstten alta: 1. en üstteki kitap
    room_id: int | None = None
    where: str | None = None         # "kitaplığın en alt rafında"


class StackOut(BaseModel):
    id: int
    name: str
    item_ids: list[int]


class ObservationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    room_id: int | None
    status: str
    error: str | None
    created_at: datetime


class PlaceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    text: str
    anchor_id: int | None
    seen_at: datetime | None
    count: int | None = None
    sighting_id: int | None = None
    evidence_url: str | None = None


class WhereaboutsOut(BaseModel):
    item: ItemOut
    last_seen: PlaceOut | None
    most_frequent: list[PlaceOut]


class AskIn(BaseModel):
    question: str


class EvidenceOut(BaseModel):
    item_id: int
    item_name: str
    sighting_id: int
    text: str
    seen_at: datetime | None = None
    evidence_url: str | None = None
    reference_urls: list[str] = []


class AskOut(BaseModel):
    answer: str
    items: list[int]
    facts: str
    evidences: list[EvidenceOut] = []


class VoiceAskOut(AskOut):
    transcript: str


class VoiceNoteOut(BaseModel):
    transcript: str
    sighting_id: int
    item_id: int
    item_name: str
    room_id: int
    anchor_id: int
    anchor_name: str
    relation: Relation
    detail: dict
    text: str

from datetime import datetime
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints

from .models import Relation

# models.py sütun sınırları. PostgreSQL uzun değeri 500 ile reddetmeden önce 422 dönülür.
ITEM_NAME_MAX = 200


def _single_line(value: Any) -> Any:
    """Adlar LLM'e giden olgu metnine girer. Satır sonu içeren bir ad oraya sahte olgu satırı ekleyebilir."""
    if isinstance(value, str) and any(c in value for c in "\r\n\v\f\x85\u2028\u2029"):
        raise ValueError("satır sonu karakteri içeremez")
    return value


def _max_item_name(value: str) -> str:
    if len(value.strip()) > ITEM_NAME_MAX:
        raise ValueError(f"en çok {ITEM_NAME_MAX} karakter olabilir")
    return value


def _alias_list(value: str) -> str:
    for alias in value.split(","):
        _max_item_name(alias)
    return value


# Satır sonu denetimi kırpmadan önce çalışır. "ad\n" sessizce "ad" olmaz.
SingleLine = BeforeValidator(_single_line)
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120), SingleLine]
ItemName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=ITEM_NAME_MAX), SingleLine]
DetectorPrompt = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80), SingleLine]
AliasList = Annotated[str, AfterValidator(_alias_list), SingleLine]  # virgülle ayrılmış takma adlar
BookTitle = Annotated[str, AfterValidator(_max_item_name), SingleLine]  # boş başlığı create_stack 400 ile reddeder


class RoomIn(BaseModel):
    name: Name


# Çıktı şemaları girdi şemalarından türemez: eski kayıtlar okunurken yeni kurallara takılmasın.
class RoomOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str


class AnchorIn(BaseModel):
    name: Name                       # "çalışma masası"
    detector_prompt: DetectorPrompt  # "desk" ya da eşanlamlılar: "desk, table"
    shelf_levels: int | None = Field(default=None, ge=1)


class AnchorOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    room_id: int
    name: str
    detector_prompt: str
    shelf_levels: int | None = None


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
    shelf_level: int | None = Field(default=None, ge=1)


class StackIn(BaseModel):
    name: Name
    titles: list[BookTitle]          # üstten alta: 1. en üstteki kitap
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

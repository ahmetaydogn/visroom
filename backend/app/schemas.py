from datetime import datetime
from typing import Annotated, Any, Self

from pydantic import (
    AfterValidator, BaseModel, BeforeValidator, ConfigDict, Field, StringConstraints,
    field_serializer, field_validator, model_validator,
)
from pydantic.json_schema import SkipJsonSchema

from .config import get_settings
from .media import mask_local_paths
from .models import ObservationSource, Relation
from .textmatch import name_key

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
Alias = Annotated[str, StringConstraints(strip_whitespace=True, max_length=ITEM_NAME_MAX), SingleLine]
ShelfLevels = Annotated[int, Field(ge=1)]


class RoomIn(BaseModel):
    name: Name


class SetupAnchor(BaseModel, extra="forbid"):
    key: str
    name: Name
    shelf_levels: ShelfLevels | None = None


class SetupItem(BaseModel, extra="forbid"):
    key: str
    name: ItemName | None = None
    item_id: int | None = Field(default=None, gt=0, strict=True)

    @model_validator(mode="after")
    def one_target(self) -> Self:
        if len(self.model_fields_set & {"name", "item_id"}) != 1 or (self.name is None and self.item_id is None):
            raise ValueError("Yeni eşya için ad veya kayıtlı eşya için kimlik gönder.")
        return self


class SetupConfirmation(BaseModel, extra="forbid"):
    room_name: Name | None = None
    room_id: int | None = Field(default=None, gt=0)
    anchors: list[SetupAnchor] = Field(default_factory=list)
    items: list[SetupItem] = Field(default_factory=list)
    scan: bool = True
    large_model: bool = False


# Çıktı şemaları girdi şemalarından türemez: eski kayıtlar okunurken yeni kurallara takılmasın.
class RoomOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    name: str


class AnchorIn(BaseModel):
    name: Name                       # "çalışma masası"
    detector_prompt: DetectorPrompt  # "desk" ya da eşanlamlılar: "desk, table"
    shelf_levels: ShelfLevels | None = None


class _Patch(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"minProperties": 1})

    @model_validator(mode="after")
    def check_changes(self) -> Self:
        if not self.model_fields_set:
            raise ValueError("en az bir alan gönderin")
        return self


class RoomPatch(_Patch):
    name: Name


class _DetectorPatch(_Patch):
    # Gönderilmeyen alan modelde None kalır. İstekte ve OpenAPI'de açık null yalnızca raf sayısına aittir.
    detector_prompt: DetectorPrompt | SkipJsonSchema[None] = Field(default_factory=lambda: None)

    @field_validator("name", "detector_prompt", check_fields=False)
    @classmethod
    def reject_null(cls, value: str | None) -> str:
        if value is None:
            raise ValueError("null olamaz")
        return value


class AnchorPatch(_DetectorPatch):
    name: Name | SkipJsonSchema[None] = Field(default_factory=lambda: None)
    shelf_levels: ShelfLevels | None = None


class ItemPatch(_DetectorPatch):
    name: ItemName | SkipJsonSchema[None] = Field(default_factory=lambda: None)
    aliases: list[Alias] = Field(default_factory=list)

    @field_validator("aliases")
    @classmethod
    def unique_aliases(cls, values: list[str]) -> list[str]:
        names = {}
        for value in values:
            if key := name_key(value):
                names.setdefault(key, value)
        return list(names.values())


class AnchorOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    room_id: int
    name: str
    detector_prompt: str
    shelf_levels: int | None = None


class ItemMerge(BaseModel, extra="forbid"):
    into: int = Field(gt=0, strict=True)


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


class StackMemberOut(BaseModel):
    item_id: int
    item_name: str
    position: int


class StackListOut(BaseModel):
    id: int
    name: str
    members: list[StackMemberOut]


class ObservationOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    room_id: int | None
    source: ObservationSource
    status: str
    error: str | None
    created_at: datetime
    stalled: bool
    retryable: bool
    local_fallback: bool  # bulut yanıt vermediği için yerel modelle tarandı
    large_local_model: bool

    @field_serializer("error")
    def safe_error(self, value: str | None) -> str | None:
        if value and self.retryable:
            value = value.removesuffix(" Yeniden yükleyin.")  # Eski kuyruk hatasında dosya hâlâ kullanılabilir.
        # Eski kayıtlardaki hata metni de yerel yolu açığa çıkarmasın.
        return mask_local_paths(value, get_settings().media_dir) if value else value


class ObservationListOut(ObservationOut):
    room_name: str | None
    sighting_count: int
    preview_url: str | None


class BookCandidateOut(BaseModel):
    key: str
    title: str
    author: str | None
    sure: bool
    readable: bool  # raf katı fotoğrafta sırtları okutacak kadar büyük mü
    anchor_id: int | None
    anchor_name: str | None
    shelf_level: int | None
    bbox: list[float] | None
    confidence: float
    seen_at: datetime


class BookSelection(BaseModel, extra="forbid"):
    key: str
    name: ItemName


class BooksIn(BaseModel, extra="forbid"):
    books: list[BookSelection] = Field(min_length=1, max_length=200)

    @field_validator("books")
    @classmethod
    def distinct_keys(cls, books: list[BookSelection]) -> list[BookSelection]:
        if len({book.key for book in books}) != len(books):
            raise ValueError("Her kitap yalnızca bir kez seçilebilir.")
        return books


class BooksOut(BaseModel):
    added: list[ItemOut]
    skipped: list[str]
    unlocated: int


class ObservationSightingOut(BaseModel):
    sighting_id: int
    item_id: int
    item: str
    anchor_id: int | None
    anchor: str | None
    seen_at: datetime
    evidence_url: str | None
    relation: Relation | None
    detail: dict
    text: str
    title: str
    confidence: float
    bbox: list[int] | None


class SystemStatusOut(BaseModel):
    """Tek bakışta sistem durumu. API anahtarı, bağlantı adresi ve yerel dosya yolu buraya EKLENMEZ."""
    rooms: int
    anchors: int
    items: int
    references: int
    observations: int
    sightings: int
    queued_observations: int
    processing_observations: int
    max_upload_bytes: int
    video_max_upload_bytes: int
    video_max_seconds: float
    redis_ok: bool                   # False: kuyruğa ulaşılamıyor, aşağıdaki üç alan bilinmiyor
    queue_visroom: int | None        # bekleyen fotoğraf, video ve referans işleri
    queue_voice: int | None
    workers: int | None
    llm_provider: str
    vlm_provider: str
    item_vlm_enabled: bool
    vlm_enabled: bool
    vlm_missing_items_enabled: bool
    vlm_reference_search_enabled: bool
    setup_check_enabled: bool
    setup_note_enabled: bool
    twin_anchors_enabled: bool
    surface_check_enabled: bool
    large_model_available: bool
    notebook_specialist_enabled: bool
    video_delete_raw_after_process: bool
    media_bytes: int


class PlaceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    text: str
    title: str
    shelf_level: int | None
    anchor_id: int | None
    anchor_name: str | None
    room_id: int | None
    room_name: str | None
    relation: Relation | None
    source: ObservationSource | None
    seen_at: datetime | None
    count: int | None = None
    sighting_id: int | None = None
    evidence_url: str | None = None


class ItemOverviewOut(BaseModel):
    item: ItemOut
    last_seen: PlaceOut | None
    sighting_count: int
    reference_count: int
    pending_reference_count: int
    reference_url: str | None


class ItemSightingOut(BaseModel):
    sighting_id: int
    observation_id: int
    seen_at: datetime
    text: str
    title: str
    relation: Relation
    anchor_id: int
    anchor_name: str
    room_id: int
    room_name: str
    detail: dict
    confidence: float
    source: ObservationSource
    evidence_url: str | None


class WhereaboutsOut(BaseModel):
    item: ItemOut
    last_seen: PlaceOut | None
    most_frequent: list[PlaceOut]


class AskIn(BaseModel):
    question: str
    use_llm: bool = False            # True: tek eşyalı basit soruda da hazır şablon yerine LLM yanıtlar


class EvidenceOut(BaseModel):
    item_id: int
    item_name: str
    room_name: str | None
    sighting_id: int
    text: str
    title: str
    seen_at: datetime | None = None
    evidence_url: str | None = None
    reference_urls: list[str] = []


class AskOut(BaseModel):
    answer: str
    items: list[int]
    facts: str
    evidences: list[EvidenceOut] = []
    # True: LLM'siz hazır yanıt, istenirse use_llm ile dil modeline yeniden sorulabilir.
    # "Masanın üstünde ne var?" yanıtı da LLM'sizdir ama use_llm onu değiştirmez, bu yüzden False kalır.
    quick: bool = False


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
    title: str

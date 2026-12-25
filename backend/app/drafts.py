"""Oda kurulumunun geçici dosyaları. API ve worker aynı medya dizinini paylaşır."""

import logging
import os
import re
import shutil
import uuid
from contextlib import ExitStack, contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, Field, ValidationError, model_validator

from .media import mask_local_paths, resolve_media_path
from .textmatch import prompt_list

log = logging.getLogger(__name__)
LIFETIME = timedelta(hours=24)
STALL_AFTER = timedelta(minutes=30)
DRAFT_ID = re.compile(r"[0-9a-f]{32}")
MAX_VIDEO_FRAMES = 10
MAX_NOTE_OBJECTS = 24  # 12 iken gerçek bir videoda ikinci masa ve komodin sessizce kesildi
MAX_SENTENCES = 60
MAX_SENTENCE_LENGTH = 300


class Sentence(BaseModel):
    start: float = Field(ge=0, allow_inf_nan=False)
    end: float = Field(ge=0, allow_inf_nan=False)
    text: str = Field(min_length=1, max_length=MAX_SENTENCE_LENGTH)

    @model_validator(mode="after")
    def check_time(self):
        if self.end < self.start:
            raise ValueError("Cümle bitişi başlangıçtan önce olamaz.")
        return self


class Photo(BaseModel):
    filename: str = Field(pattern=r"^[0-9a-f]{32}\.[a-z]+$")
    width: int
    height: int


class SimilarItem(BaseModel):
    id: int
    name: str
    reference_count: int


def similar_items(detector_prompt: str, existing_items: tuple[tuple[int, str, str, int], ...]) -> list[SimilarItem]:
    words = set(prompt_list(detector_prompt))
    return [
        SimilarItem(id=item_id, name=name, reference_count=count)
        for item_id, name, prompt, count in existing_items if words.intersection(prompt_list(prompt))
    ]


class Suggestion(BaseModel):
    key: str
    category: Literal["anchor", "item"]
    type: str
    name: str
    detector_prompt: str
    matched_prompt: str | None = None
    photo_index: int = Field(ge=0)
    bbox: tuple[float, float, float, float]
    confidence: float
    selected: bool
    note: Literal["mine", "other", "skip"] | None = None
    check: Literal["ok", "doubt"] | None = None
    check_object: str | None = Field(default=None, max_length=40)
    renamed_from: str | None = None  # denetim türü düzelttiyse dedektörün verdiği ad
    seen_count: int = 1
    seen_photo_index: int | None = None
    similar_items: list[SimilarItem] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def read_old_suggestion(cls, data):
        # A7 taslakları 24 saat daha onaylanabilir. Eski adlardan kimlik
        # tahmin etme ve fotoğrafların toplamını tek karedeki sayı gibi sunma.
        if isinstance(data, dict) and "matched_prompt" not in data:
            similar = data.get("similar_items", [])
            if isinstance(similar, list) and all(isinstance(name, str) for name in similar):
                return {**data, "seen_count": 1, "similar_items": []}
        return data


class Draft(BaseModel):
    created_at: AwareDatetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    room_id: int | None = None
    room_name: str | None = None
    note: str | None = Field(default=None, max_length=500)
    note_missing: list[str] = Field(default_factory=list)
    note_failed: bool = False
    use_speech: bool = False
    speech: list[Sentence] = Field(default_factory=list, max_length=MAX_SENTENCES)
    speech_failed: bool = False
    status: Literal["queued", "processing", "done", "failed"] = "queued"
    video: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}\.(mp4|mov|webm|mkv|avi|m4v)$")
    photos: list[Photo] = Field(default_factory=list, max_length=MAX_VIDEO_FRAMES + MAX_NOTE_OBJECTS)
    suggestions: list[Suggestion] = Field(default_factory=list)
    error: str | None = None

    @model_validator(mode="after")
    def check_photos(self):
        if self.use_speech and not self.video:
            raise ValueError("Konuşma için video gerekli.")
        if not self.use_speech and len(self.photos) > MAX_VIDEO_FRAMES:
            raise ValueError("Çok fazla anahtar kare.")
        if self.video is None and not 1 <= len(self.photos) <= 3:
            raise ValueError("Fotoğraf taslağında 1–3 fotoğraf olmalı.")
        if self.video and self.status == "done" and not self.photos:
            raise ValueError("Tamamlanan video taslağında en az bir kare olmalı.")
        return self


class DraftBusy(Exception):
    """Başka bir süreç taslağı onaylıyor veya siliyor."""


class DraftFiles:
    def __init__(self, media_dir: str | Path, draft_id: str):
        if not DRAFT_ID.fullmatch(draft_id):
            raise FileNotFoundError
        self.root = Path(media_dir).resolve()
        self.directory = self.root / "setup" / draft_id
        self.id = draft_id
        self._check()

    def _check(self) -> None:
        if self.directory.resolve() != self.directory:
            raise FileNotFoundError

    def file(self, filename: str) -> Path:
        path = self.directory / filename
        if path.parent != self.directory or resolve_media_path(str(path), self.root) != path:
            raise FileNotFoundError
        return path

    def load(self) -> Draft:
        try:
            return Draft.model_validate_json(self.file("draft.json").read_bytes())
        except ValidationError:
            raise FileNotFoundError from None

    def save(self, draft: Draft, *, update: bool = False) -> None:
        # Silinmiş taslağı worker yeniden oluşturamaz. Okuyucu ya eski ya yeni JSON'u görür.
        self._check()
        temp = self.directory / f"{uuid.uuid4().hex}.tmp"
        try:
            with temp.open("x", encoding="utf-8") as stream:
                stream.write(draft.model_dump_json())
            # Windows'ta açık video klasörün silinmesini geciktirebilir. İptalde
            # kaldırılan JSON'u worker bu klasörde yeniden oluşturmamalı.
            target = self.file("draft.json") if update else self.directory / "draft.json"
            os.replace(temp, target)
        finally:
            temp.unlink(missing_ok=True)

    def save_frame(self, frame, rollback: ExitStack) -> Photo:
        self.file("draft.json")  # İptal edilen taslak için dosya oluşturma.
        path = self.directory / f"{uuid.uuid4().hex}.jpg"
        with path.open("xb") as out:
            rollback.callback(path.unlink, missing_ok=True)
            frame.save(out, "JPEG", quality=92)
        return Photo(filename=path.name, width=frame.width, height=frame.height)

    def public(self, draft: Draft) -> dict:
        prefix = f"/room-drafts/{self.id}"
        active = draft.status in ("queued", "processing")
        return {
            "id": self.id, "room_id": draft.room_id, "room_name": draft.room_name,
            "note": draft.note, "note_missing": draft.note_missing, "note_failed": draft.note_failed,
            "use_speech": draft.use_speech, "speech": [s.model_dump() for s in draft.speech],
            "speech_failed": draft.speech_failed,
            "status": draft.status, "created_at": draft.created_at, "video": draft.video is not None,
            "stalled": active and datetime.now(timezone.utc) - draft.created_at > STALL_AFTER,
            "error": mask_local_paths(draft.error, self.root) if draft.error else None,
            "photos": [
                {"width": p.width, "height": p.height, "preview_url": f"{prefix}/photos/{i}"}
                for i, p in enumerate(draft.photos)
            ],
            "suggestions": [
                {**s.model_dump(), "image_url": f"{prefix}/suggestions/{s.key}/image"}
                for s in draft.suggestions
            ],
        }

    def discard(self) -> None:
        self._check()
        shutil.rmtree(self.directory)

    @contextmanager
    def consume(self):
        """mkdir süreçler arasında atomiktir. Başarısız onayda kilidi kaldır, taslak dosyalarını bırak."""
        self._check()
        marker = self.directory / ".busy"
        try:
            marker.mkdir()
        except FileExistsError:
            raise DraftBusy from None
        try:
            yield self.load()
        except BaseException:
            marker.rmdir()
            raise
        # Commit sonrası temizlik hatası ikinci bir onaya yol açmasın.
        try:
            (self.directory / "draft.json").unlink(missing_ok=True)
            self.discard()
        except OSError:
            log.warning("Kullanılmış oda taslağı temizlenemedi", exc_info=True)


def cleanup_drafts(media_dir: str | Path, *, now: datetime, dry_run: bool = False) -> tuple[int, int]:
    """Süresi dolan taslakları ve yarıda kalmış eski yüklemeleri temizle."""
    setup = Path(media_dir).resolve() / "setup"
    if not setup.is_dir() or setup.resolve() != setup:
        return 0, 0
    count = errors = 0
    for directory in setup.iterdir():
        if not DRAFT_ID.fullmatch(directory.name) or not directory.is_dir() or directory.is_symlink():
            continue
        try:
            files = DraftFiles(media_dir, directory.name)
            try:
                created = files.load().created_at
            except FileNotFoundError:
                created = datetime.fromtimestamp(directory.stat().st_mtime, timezone.utc)
            if now - created <= LIFETIME:
                continue
            marker = directory / ".busy"
            if marker.exists():
                if now.timestamp() - marker.stat().st_mtime <= LIFETIME.total_seconds():
                    continue
            elif not dry_run:
                try:
                    marker.mkdir()
                except FileExistsError:
                    continue
            if not dry_run:
                files.discard()
            count += 1
        except FileNotFoundError:
            continue
        except OSError:
            log.warning("Oda taslağı temizlenemedi", exc_info=True)
            errors += 1
    return count, errors

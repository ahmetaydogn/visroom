from __future__ import annotations

import logging
import os
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Annotated
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import RedisError
from redis.retry import Retry
from rq import Queue, Worker
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session
from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from . import jobs, llm, observation_books, removal, room_setup, ui_reads
from .config import get_settings
from .db import get_session, init_db
from .drafts import Draft, DraftBusy, DraftFiles, Photo, cleanup_drafts
from .media import MediaReadError, photo_size, render_jpeg_thumbnail, resolve_media_path
from .models import (
    Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting, Stack, StackMember,
)
from .reference_files import file_digest, reference_groups
from .schemas import (
    AliasList, AnchorIn, AnchorOut, AnchorPatch, AskIn, AskOut, BookCandidateOut, BooksIn, BooksOut,
    DetectorPrompt, ItemMerge, ItemName, ItemOut, ItemPatch,
    ItemReferenceOut, ItemOverviewOut, ItemSightingOut, ManualSightingIn, ObservationListOut, ObservationOut,
    ObservationSightingOut, PlaceOut, RoomIn, RoomOut, RoomPatch, StackIn, StackListOut, StackOut, SystemStatusOut,
    Name, SetupConfirmation, VoiceAskOut, VoiceNoteOut, WhereaboutsOut, reference_image_url,
)
from .spatial import describe
from .textmatch import find_items, name_key, parse_placement, parse_relation, parse_shelf_level, room_mentions
from .whereabouts import last_seen, most_frequent, place_title

log = logging.getLogger("visroom.api")

QUEUE_DOWN = "iş kuyruğuna ulaşılamadı"
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1"})
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
PageLimit = Annotated[int, Query(ge=1, le=200)]
PageOffset = Annotated[int, Query(ge=0)]


def _is_local_origin(origin: str) -> bool:
    try:
        url = urlparse(origin)
        return url.scheme in ("http", "https") and url.hostname in LOCAL_HOSTS
    except ValueError:  # "http://[bozuk" gibi ayrıştırılamayan adres
        return False


class CrossSiteGuardMiddleware:
    """Kullanıcının açtığı başka bir site, tarayıcı üzerinden bu şifresiz API'ye yazma isteği gönderemesin (CSRF).
    Tarayıcı dışındaki yerel istemciler bu başlıkları göndermez, onlara karışılmaz."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_same_origin(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Cross-Origin-Resource-Policy"] = "same-origin"
            await send(message)

        if scope["type"] == "http" and scope["method"] not in SAFE_METHODS:
            headers = Headers(scope=scope)
            cross_site = headers.get("sec-fetch-site", "").strip().lower() == "cross-site"
            if cross_site or not all(map(_is_local_origin, headers.getlist("origin"))):
                response = JSONResponse({"detail": "başka bir siteden gelen istek reddedildi"}, status_code=403)
                await response(scope, receive, send_same_origin)
                return
        await self.app(scope, receive, send_same_origin)


class VisroomAPI(FastAPI):
    def build_middleware_stack(self) -> ASGIApp:
        # Starlette 500 yanıtlarını add_middleware ile eklenen katmanların dışında üretir.
        return CrossSiteGuardMiddleware(super().build_middleware_stack())


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    Path(get_settings().media_dir).mkdir(parents=True, exist_ok=True)
    init_db()
    yield


app = VisroomAPI(title="Visroom", version="0.1.0", lifespan=lifespan)
# Kendi alan adını 127.0.0.1'e çözdüren site (DNS rebinding) hiçbir uca ulaşamaz.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=[*sorted(LOCAL_HOSTS), "testserver"])
WEB_DIR = Path(__file__).resolve().parent.parent.parent / "web"
if not WEB_DIR.exists():  # docker içinde
    WEB_DIR = Path("/srv/web")


class WebAssets(StaticFiles):
    async def get_response(self, path: str, scope: Scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        # Windows kayıt defterindeki uzantı eşlemeleri modül yüklemeyi bozmamalı.
        mime = {".js": "text/javascript", ".css": "text/css"}.get(Path(path).suffix.lower())
        if mime and response.status_code == 200:
            response.headers["Content-Type"] = f"{mime}; charset=utf-8"
        return response


app.mount("/assets", WebAssets(directory=WEB_DIR / "assets", check_dir=False), name="assets")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html", media_type="text/html", headers={
        "Cache-Control": "no-cache",
        "Content-Security-Policy": (
            "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob:; "
            "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        ),
    })


ALLOWED_UPLOAD_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"})
VIDEO_CONTENT_TYPES = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
    "video/x-msvideo": ".avi",
    "video/x-m4v": ".m4v",
}
ALLOWED_VIDEO_SUFFIXES = frozenset(VIDEO_CONTENT_TYPES.values())
ALLOWED_AUDIO_SUFFIXES = frozenset({".wav", ".mp3", ".m4a", ".ogg", ".webm", ".flac", ".opus", ".aac", ".mp4"})
AUDIO_CONTENT_TYPES = {
    "audio/webm": ".webm",
    "audio/ogg": ".ogg",
    "audio/wav": ".wav",
    "audio/x-wav": ".wav",
    "audio/wave": ".wav",
    "audio/mpeg": ".mp3",
    "audio/mp3": ".mp3",
    "audio/mp4": ".m4a",
    "audio/x-m4a": ".m4a",
    "audio/m4a": ".m4a",
    "audio/flac": ".flac",
    "audio/aac": ".aac",
    "audio/opus": ".opus",
}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
IMAGE_HEADERS = {"Cache-Control": "private, max-age=300"}
_UPLOAD_CHUNK = 1024 * 1024


def _save_upload(
    file: UploadFile, kind: str, allowed_suffixes: frozenset[str] = ALLOWED_UPLOAD_SUFFIXES,
    content_types: dict[str, str] | None = None, max_bytes: int = MAX_UPLOAD_BYTES,
) -> str:
    """Dosyayı parça parça yaz. Boyut sınırı aşılırsa veya yazma başarısız olursa kısmi dosyayı sil."""
    suffix = Path(file.filename or "").suffix.lower()
    # MediaRecorder uzantısız bir "blob" gönderebilir. Açık bir uzantıyı MIME türüyle değiştirme.
    if not suffix and content_types:
        mime = (file.content_type or "").split(";")[0].strip().lower()
        suffix = content_types.get(mime, "")
    if suffix not in allowed_suffixes:
        if allowed_suffixes == ALLOWED_UPLOAD_SUFFIXES:
            allowed = "jpg, jpeg, png, webp, heic, heif"
        else:
            allowed = ", ".join(sorted(ext.lstrip(".") for ext in allowed_suffixes))
        raise HTTPException(400, f"desteklenmeyen dosya türü: {suffix or '(uzantısız)'}; izinli: {allowed}")
    path = Path(get_settings().media_dir) / kind / f"{uuid.uuid4().hex}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    try:
        with path.open("wb") as out:
            while chunk := file.file.read(_UPLOAD_CHUNK):
                size += len(chunk)
                if size > max_bytes:
                    raise HTTPException(413, f"dosya {max_bytes // (1024 * 1024)} MB sınırını aşıyor")
                out.write(chunk)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return str(path)


def _save_video(video: UploadFile, folder: str) -> str:
    return _save_upload(
        video, folder, ALLOWED_VIDEO_SUFFIXES, VIDEO_CONTENT_TYPES,
        max_bytes=get_settings().video_max_upload_bytes,
    )


@contextmanager
def _short_session(request: Request) -> Iterator[Session]:
    """Yalnızca hızlı SQL için açılan oturum. `Depends(get_session)` oturumu yanıt bitene kadar açık tutar: Whisper
    veya LLM beklenirken havuzdan bağlantı tükenirdi. Testlerdeki `dependency_overrides[get_session]` geçerlidir."""
    provided = request.app.dependency_overrides.get(get_session, get_session)()
    if isinstance(provided, Iterator):
        with contextmanager(lambda: provided)() as db:
            yield db
    else:
        yield provided


def _voice_prompt(db: Session, max_chars: int = 400) -> str | None:
    """Whisper için kayıtlı adları ilk yazımlarını koruyarak ve bölmeden birleştir."""
    def names() -> Iterator[str]:
        for name, aliases in db.execute(select(Item.name, Item.aliases).order_by(Item.id)):
            yield name
            yield from aliases
        yield from db.scalars(select(Anchor.name).order_by(Anchor.id))
        yield from db.scalars(select(Room.name).order_by(Room.id))

    seen: set[str] = set()
    prompt = ""
    for raw in names():
        name = " ".join(raw.split())
        key = name_key(name)
        if not key or key in seen:
            continue
        candidate = f"{prompt}, {name}" if prompt else name
        if len(candidate) <= max_chars:
            seen.add(key)
            prompt = candidate
            if len(prompt) == max_chars:
                break
    return prompt or None


def _transcribe_upload(audio: UploadFile, request: Request) -> str:
    path = _save_upload(audio, "voice", ALLOWED_AUDIO_SUFFIXES, AUDIO_CONTENT_TYPES)
    try:
        with _short_session(request) as db:
            prompt = _voice_prompt(db)
        text = jobs.run_transcription(path, initial_prompt=prompt) if prompt else jobs.run_transcription(path)
    except TimeoutError:
        raise HTTPException(504, "ses işleme zaman aşımına uğradı") from None
    except (RedisError, RuntimeError):
        raise HTTPException(503, "ses işleme servisi şu an yanıt veremedi") from None
    finally:
        Path(path).unlink(missing_ok=True)
    transcript = " ".join(text.split())
    if not transcript:
        raise HTTPException(400, "seste anlaşılır konuşma bulunamadı")
    return transcript


# --- sistem durumu ---
def _queue_status() -> dict[str, bool | int | None]:
    """Kuyruk uzunlukları ve worker sayısı. Redis'e ulaşılamaması da gösterilecek bir durumdur, hata değildir."""
    try:
        # Durum şeridi beklemesin: redis-py varsayılan olarak artan aralıklarla yeniden dener.
        with Redis.from_url(
            get_settings().redis_url, socket_connect_timeout=1, socket_timeout=2, retry=Retry(NoBackoff(), 0),
        ) as conn:
            return {
                "queue_visroom": Queue(jobs.QUEUE_NAME, connection=conn).count,
                "queue_voice": Queue(jobs.VOICE_QUEUE, connection=conn).count,
                "workers": len(Worker.all(connection=conn)),  # count(), kapanmış worker'ın kalıntısını da sayar
                "redis_ok": True,
            }
    except Exception as e:  # bozuk REDIS_URL ValueError verir, ayrıntısı parola içerebilir
        log.warning("kuyruk durumu okunamadı (%s)", type(e).__name__)
        return {"queue_visroom": None, "queue_voice": None, "workers": None, "redis_ok": False}


_media_lock = Lock()
_media_cache: tuple[Path, float, int] | None = None


def _cached_media_bytes(media_dir: str | Path) -> int:
    """Aynı anda gelen durum istekleri tek sayımı paylaşır."""
    global _media_cache
    root = Path(media_dir).resolve()
    with _media_lock:
        if _media_cache is not None:
            folder, expires, total = _media_cache
            if folder == root and time.monotonic() < expires:
                return total
        total = _media_bytes(root)
        _media_cache = root, time.monotonic() + 300, total
        return total


def _media_bytes(root: Path) -> int:
    """Medya klasöründeki dosyaların toplam boyutu. Bağlantılar izlenmez, okunamayan dosya ve klasör atlanır."""
    total = 0
    for folder, subfolders, names in os.walk(root):
        if Path(folder).resolve() != Path(folder):  # os.walk Windows dizin bağlantılarına (junction) girer
            subfolders.clear()
            continue
        for name in names:
            path = Path(folder, name)
            try:
                if not path.is_symlink():
                    total += path.stat().st_size
            except OSError:  # sayım sırasında silinmiş olabilir
                continue
    return total


@app.get("/status", response_model=SystemStatusOut)
def system_status(request: Request):
    """Kayıt sayıları, kuyruk, seçili sağlayıcılar ve disk kullanımı. Gizli ayar ve dosya yolu döndürmez."""
    with _short_session(request) as db:
        counts = ui_reads.row_counts(db)
    s = get_settings()
    return SystemStatusOut(
        **counts, **_queue_status(), llm_provider=s.llm_provider, vlm_provider=s.vlm_provider,
        vlm_enabled=s.vlm_enabled, vlm_missing_items_enabled=s.vlm_missing_items_enabled,
        vlm_reference_search_enabled=s.reference_search_active, item_vlm_enabled=s.item_vlm_enabled,
        setup_check_enabled=s.setup_check_active, setup_note_enabled=s.setup_note_active,
        twin_anchors_enabled=s.twin_anchors_active, surface_check_enabled=s.surface_check_active,
        large_model_available=s.large_model_available,
        notebook_specialist_enabled=bool(s.notebook_specialist_weights.strip()),
        max_upload_bytes=MAX_UPLOAD_BYTES, video_max_upload_bytes=s.video_max_upload_bytes,
        video_max_seconds=s.video_max_candidates / s.video_sample_fps if s.video_sample_fps > 0 else 0,
        video_delete_raw_after_process=s.video_delete_raw_after_process, media_bytes=_cached_media_bytes(s.media_dir),
    )


# --- odalar ve çapalar ---
def _commit_change(db: Session, conflict: str = "kayıt başka bir işlemle çakıştı") -> None:
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, conflict) from None


@app.post("/room-drafts")
def create_room_draft(
    images: list[UploadFile] | None = File(None), video: list[UploadFile] | None = File(None),
    room_id: int | None = Form(None), note: str | None = Form(None), use_speech: bool = Form(False),
    room_name: Annotated[Name | None, Form()] = None, db: Session = Depends(get_session),
):
    note = " ".join((note or "").split()) or None
    if use_speech and (not video or not get_settings().setup_note_active):
        raise HTTPException(422, {"field": "use_speech", "message": "Konuşma için video ve açık kurulum notları gerekli."})
    if note and not get_settings().setup_note_active:
        raise HTTPException(422, {"field": "note", "message": "Kurulum notları kapalı."})
    if note and len(note) > 500:
        raise HTTPException(422, {"field": "note", "message": "Not en fazla 500 karakter olabilir."})
    # Tekil UploadFile aynı alan birkaç kez gönderildiğinde yalnızca son dosyayı görür.
    if bool(images) == bool(video) or len(images or ()) > 3 or len(video or ()) > 1:
        raise HTTPException(400, "1–3 fotoğraf veya tek bir video seç.")
    if video and video[0].size == 0:
        raise HTTPException(400, "Video dosyası boş.")
    if room_id is not None:
        room = db.get(Room, room_id)
        if room is None:
            raise HTTPException(404, "Oda bulunamadı.")
        room_name = room.name
    root = get_settings().media_dir
    cleanup_drafts(root, now=datetime.now(timezone.utc))
    try:
        files = DraftFiles(root, uuid.uuid4().hex)
        files.directory.mkdir(parents=True)
    except OSError:
        raise HTTPException(500, "Taslak klasörü açılamadı.") from None
    try:
        photos = []
        for image in images or ():
            path = Path(_save_upload(image, str(files.directory)))
            width, height = photo_size(files.file(path.name))
            photos.append(Photo(filename=path.name, width=width, height=height))
        filename = Path(_save_video(video[0], str(files.directory))).name if video else None
        draft = Draft(room_id=room_id, room_name=room_name, photos=photos, video=filename, note=note,
                      use_speech=use_speech)
        files.save(draft)
        try:
            jobs.enqueue_discovery(files.id)
        except Exception as exc:
            raise HTTPException(503, QUEUE_DOWN) from exc
    except BaseException as exc:
        files.discard()
        if isinstance(exc, MediaReadError):
            raise HTTPException(400, "Fotoğraf okunamadı.") from None
        raise
    return files.public(draft)


@contextmanager
def _draft_files(draft_id: str):
    try:
        yield DraftFiles(get_settings().media_dir, draft_id)
    except DraftBusy:
        raise HTTPException(409, "Taslak başka bir işlemde kullanılıyor.") from None
    except FileNotFoundError:
        raise HTTPException(404, "Taslak veya fotoğraf bulunamadı.") from None


@app.get("/room-drafts/{draft_id}")
def get_room_draft(draft_id: str):
    with _draft_files(draft_id) as files:
        return files.public(files.load())


@app.get("/room-drafts/{draft_id}/photos/{n}")
def draft_photo(draft_id: str, n: int):
    with _draft_files(draft_id) as files:
        photos = files.load().photos
        if not 0 <= n < len(photos):
            raise HTTPException(404, "Fotoğraf bulunamadı.")
        return _photo_preview(str(files.file(photos[n].filename)), "fotoğraf", 1280)


@app.get("/room-drafts/{draft_id}/suggestions/{key}/image")
def draft_suggestion(draft_id: str, key: str):
    with _draft_files(draft_id) as files:
        data = room_setup.preview(files, files.load(), key)
        return Response(data, media_type="image/jpeg", headers=IMAGE_HEADERS)


@app.post("/room-drafts/{draft_id}/confirm")
def confirm_room_draft(draft_id: str, body: SetupConfirmation, db: Session = Depends(get_session)):
    with _draft_files(draft_id) as files, files.consume() as draft:
        return room_setup.confirm_setup(db, files, draft, body)


@app.delete("/room-drafts/{draft_id}")
def delete_room_draft(draft_id: str):
    with _draft_files(draft_id) as files, files.consume():
        return {"deleted": True}


@app.post("/rooms", response_model=RoomOut)
def create_room(body: RoomIn, db: Session = Depends(get_session)):
    room = Room(name=body.name)
    db.add(room)
    _commit_change(db, f"bu adla bir oda zaten var: {body.name}")
    return room


@app.patch("/rooms/{room_id}", response_model=RoomOut)
def edit_room(room_id: int, body: RoomPatch, db: Session = Depends(get_session)):
    room = db.get(Room, room_id, with_for_update=True)
    if room is None:
        raise HTTPException(404, "oda yok")
    room.name = body.name
    _commit_change(db, f"bu adla bir oda zaten var: {body.name}")
    return room


@app.delete("/rooms/{room_id}")
def delete_room(room_id: int, cascade: bool = False, db: Session = Depends(get_session)):
    return removal.delete_room(db, room_id, cascade, get_settings().media_dir)


@app.get("/rooms", response_model=list[RoomOut])
def list_rooms(db: Session = Depends(get_session)):
    return ui_reads.rooms(db)


@app.post("/rooms/{room_id}/anchors", response_model=AnchorOut)
def create_anchor(room_id: int, body: AnchorIn, db: Session = Depends(get_session)):
    if not db.get(Room, room_id):
        raise HTTPException(404, "oda yok")
    anchor = Anchor(room_id=room_id, **body.model_dump())
    db.add(anchor)
    db.commit()
    return anchor


@app.get("/rooms/{room_id}/anchors", response_model=list[AnchorOut])
def list_anchors(room_id: int, db: Session = Depends(get_session)):
    return ui_reads.anchors(db, room_id)


@app.patch("/anchors/{anchor_id}", response_model=AnchorOut)
def edit_anchor(anchor_id: int, body: AnchorPatch, db: Session = Depends(get_session)):
    anchor = db.get(Anchor, anchor_id, with_for_update=True)
    if anchor is None:
        raise HTTPException(404, "çapa yok")
    for key, value in body.model_dump(exclude_unset=True).items():
        setattr(anchor, key, value)
    _commit_change(db)
    return anchor


@app.delete("/anchors/{anchor_id}")
def delete_anchor(anchor_id: int, cascade: bool = False, db: Session = Depends(get_session)):
    return removal.delete_anchor(db, anchor_id, cascade, get_settings().media_dir)


# --- eşyalar ---
def _has_where(where: str | None, room_id: int | None) -> bool:
    """Boşluk dışındaki konum cümlesi için oda zorunludur; yalnızca boşluktan oluşan metin yok sayılır."""
    if not (where and where.strip()):
        return False
    if room_id is None:
        raise HTTPException(422, {
            "code": "room_required", "field": "room_id", "message": "Konum cümlesi için oda seç.",
        })
    return True


@app.post("/items", response_model=ItemOut)
def create_item(
    # "name: ItemName = Form(...)" yazımında FastAPI, ItemName'in doğrulayıcılarını sessizce atlar.
    name: Annotated[ItemName, Form()],
    detector_prompt: Annotated[DetectorPrompt, Form()],
    aliases: Annotated[AliasList, Form()] = "",
    image: UploadFile | None = File(None),
    room_id: int | None = Form(None),
    where: str | None = Form(None),
    db: Session = Depends(get_session),
):
    """'Bu benim termosum, çalışma masamın üstünde': ad + referans foto + isteğe bağlı konum cümlesi.
    detector_prompt virgülle birden çok istem alabilir: "thermos, bottle".
    Hepsi tek commit'te yazılır: konum (odasız cümle → 422, olmayan oda → 404, anlaşılmayan cümle → 422) ya da
    fotoğraf (400/413) hatalıysa yarım kayıt kalmaz. Gömme işi ancak commit başarılı olunca kuyruğa atılır."""
    has_where = _has_where(where, room_id)
    alias_names = [a.strip() for a in aliases.split(",") if a.strip()]
    item = Item(name=name, detector_prompt=detector_prompt, aliases=alias_names)
    ref = None
    try:
        db.add(item)
        db.flush()
        sg = _manual_sighting(db, item.id, ManualSightingIn(room_id=room_id, text=where)) if has_where else None
        if image is not None:
            ref = ItemReference(item_id=item.id, image_path=_save_upload(image, "references"))
            db.add(ref)
        db.commit()
    except BaseException:
        db.rollback()
        if ref is not None:  # kayıt yoksa diskteki fotoğraf da kalmasın
            Path(ref.image_path).unlink(missing_ok=True)
        raise
    if ref is not None:
        # Eşya kalsaydı 503 alan kullanıcının yeniden denemesi aynı eşyayı ikinci kez kaydederdi.
        created = [(ItemReference, ref.id)]
        if sg is not None:
            created += [(Sighting, sg.id), (Observation, sg.observation_id)]
        _enqueue_reference(db, ref, [*created, (Item, item.id)])
    return item


@app.get("/items", response_model=list[ItemOut])
def list_items(db: Session = Depends(get_session)):
    return ui_reads.items(db)


@app.get("/items/overview", response_model=list[ItemOverviewOut])
def items_overview(db: Session = Depends(get_session)):
    return ui_reads.items_overview(db)


@app.patch("/items/{item_id}", response_model=ItemOut)
def edit_item(item_id: int, body: ItemPatch, db: Session = Depends(get_session)):
    item = db.get(Item, item_id, with_for_update=True)
    if item is None:
        raise HTTPException(404, "eşya yok")
    ref_ids = []
    if body.detector_prompt is not None and body.detector_prompt != item.detector_prompt:
        refs = select(ItemReference.id).where(ItemReference.item_id == item_id).order_by(ItemReference.id)
        ref_ids = list(db.scalars(refs))
    for key, value in body.model_dump(exclude_unset=True).items():
        setattr(item, key, value)
    _commit_change(db)
    # İlk kayıttan farklı olarak kuyruk hatasında düzenleme ve mevcut gömmeler korunur.
    if ref_ids:
        try:
            jobs.enqueue_references(ref_ids)
        except (RedisError, OSError, ValueError) as e:
            log.warning("eşya %s için %s referans yeniden gömme kuyruğuna eklenemedi (%s)",
                        item_id, len(ref_ids), type(e).__name__)
    return item


@app.post("/items/{item_id}/merge", response_model=ItemOut)
def merge_item(item_id: int, body: ItemMerge, db: Session = Depends(get_session)):
    """Kaynağın kayıtlarını hedefte birleştir ve kalan eşyayı döndür."""
    return removal.merge_item(db, item_id, body.into, get_settings().media_dir)


@app.delete("/items/{item_id}")
def delete_item(item_id: int, cascade: bool = False, db: Session = Depends(get_session)):
    return removal.delete_item(db, item_id, cascade, get_settings().media_dir)


def _enqueue_reference(db: Session, ref: ItemReference, created: list[tuple[type, int]]) -> None:
    """Gömme işini kuyruğa at. Kuyruğa ulaşılamazsa bu istekte yazılan kayıtları (yabancı anahtar sırasıyla) ve
    fotoğrafı geri al, 503 döndür: gömmesi hiç hesaplanmayacak bir referans kalmasın."""
    try:
        jobs.enqueue_reference(ref.id)
        return
    except RedisError as e:
        log.warning("referans %s kuyruğa eklenemedi (%s)", ref.id, type(e).__name__)
    image_path = ref.image_path
    try:
        for model, row_id in created:
            db.execute(delete(model).where(model.id == row_id))
        db.commit()
    except SQLAlchemyError:  # arada başka bir istek eşyaya kayıt eklemiş olabilir
        db.rollback()
        log.exception("kuyruğa eklenemeyen referansın kayıtları geri alınamadı")
        raise HTTPException(503, f"{QUEUE_DOWN}; referans fotoğrafı işlenemedi, silip yeniden ekleyin") from None
    Path(image_path).unlink(missing_ok=True)
    raise HTTPException(503, f"{QUEUE_DOWN}; kayıt geri alındı, biraz sonra yeniden deneyin")


# --- eşyanın referans fotoğrafları ---
def _reference_out(ref: ItemReference) -> ItemReferenceOut:
    return ItemReferenceOut(
        id=ref.id, item_id=ref.item_id, image_url=reference_image_url(ref.item_id, ref.id),
        has_embedding=ref.embedding is not None,
    )


@app.get("/items/{item_id}/references", response_model=list[ItemReferenceOut])
def list_references(item_id: int, db: Session = Depends(get_session)):
    if not db.get(Item, item_id):
        raise HTTPException(404, "eşya yok")
    refs = db.scalars(select(ItemReference).where(ItemReference.item_id == item_id).order_by(ItemReference.id))
    return [_reference_out(r) for r in refs]


@app.get("/items/{item_id}/references/{ref_id}/image")
def reference_image(item_id: int, ref_id: int, db: Session = Depends(get_session)) -> Response:
    ref = db.get(ItemReference, ref_id)
    if ref is None or ref.item_id != item_id or db.get(Item, item_id) is None:
        raise HTTPException(404, "referans yok")
    return _photo_preview(ref.image_path, "referans fotoğrafı", max_side=480)


def _photo_preview(image_path: str | None, label: str, max_side: int) -> Response:
    path = resolve_media_path(image_path, get_settings().media_dir)
    if path is None:
        raise HTTPException(404, f"{label} yok")
    try:
        data = render_jpeg_thumbnail(path, max_side=max_side)
    except MediaReadError:
        raise HTTPException(404, f"{label} okunamadı") from None
    return Response(data, media_type="image/jpeg", headers=IMAGE_HEADERS)


@app.post("/items/{item_id}/references", response_model=ItemReferenceOut)
def add_reference(item_id: int, image: UploadFile = File(...), db: Session = Depends(get_session)):
    """Kayıtlı eşyaya başka açıdan referans fotoğraf ekle. Gömme işi ancak commit başarılı olunca kuyruğa atılır."""
    # Aynı fotoğrafı aynı anda yükleyen iki istek birbirinin satırını görsün.
    if db.scalar(select(Item.id).where(Item.id == item_id).with_for_update()) is None:
        raise HTTPException(404, "eşya yok")
    image_path = _save_upload(image, "references")
    try:
        groups = reference_groups(db, item_id, get_settings().media_dir)
        if groups and (matches := groups.get(file_digest(Path(image_path)))):
            Path(image_path).unlink()
            return _reference_out(db.get(ItemReference, matches[0]))
        ref = ItemReference(item_id=item_id, image_path=image_path)
        db.add(ref)
        db.commit()
    except BaseException:
        db.rollback()
        Path(image_path).unlink(missing_ok=True)  # kayıt yoksa diskteki fotoğraf da kalmasın
        raise
    _enqueue_reference(db, ref, [(ItemReference, ref.id)])
    return _reference_out(ref)


@app.delete("/items/{item_id}/references/{ref_id}")
def delete_reference(item_id: int, ref_id: int, db: Session = Depends(get_session)):
    """Önce kayıt, sonra dosya silinir: commit başarısız olursa fotoğraf yerinde kalır."""
    return removal.delete_reference(db, item_id, ref_id, get_settings().media_dir)


def _placement_room_mentions(
    text: str, rooms: dict[int, str], other_names: list[str],
) -> dict[int, frozenset[int]]:
    spoken = room_mentions(text, rooms.items(), other_names)
    if len(spoken) > 1:
        ordered = sorted(spoken, key=lambda room_id: min(spoken[room_id]))
        names = ", ".join(rooms[room_id] for room_id in ordered)
        raise HTTPException(422, {
            "code": "multiple_rooms",
            "message": f"Cümlede birden çok oda geçiyor: {names}. Yalnızca eşyanın şimdi bulunduğu odayı yaz.",
        })
    return spoken


def _manual_sighting(
    db: Session, item_id: int, body: ManualSightingIn, stack_detail: dict | None = None, *,
    source: ObservationSource = ObservationSource.manual, observation_id: int | None = None,
) -> Sighting:
    """Elle veya sesle bildirilen konumu hazırla. İşlemi çağıran tamamlar. Oda veya çapa yoksa 404.
    Çapası ya da ilişkisi belirsiz konum hiç yazılmaz (422): yanlış konum, konum olmamasından kötüdür.
    Açıkça verilen anchor_id ve relation cümleden önceliklidir."""
    room = db.get(Room, body.room_id)
    if room is None:
        raise HTTPException(404, "oda yok")
    anchor: Anchor | None = None
    if body.anchor_id is not None:
        anchor = db.get(Anchor, body.anchor_id)
        if anchor is None:
            raise HTTPException(404, "çapa yok")
        if anchor.room_id != body.room_id:
            raise HTTPException(422, "çapa bu odaya ait değil")

    relation: str | None = body.relation
    detail = dict(stack_detail or {})
    if body.text:
        anchors = db.scalars(select(Anchor).where(Anchor.room_id == body.room_id).order_by(Anchor.id)).all()
        if anchor is not None:  # Seçilen çapanın adaşları cümleyi belirsizleştirmesin.
            anchors = [a for a in anchors if a.id == anchor.id or name_key(a.name) != name_key(anchor.name)]
        item = db.get(Item, item_id)
        item_names = [item.name, *(item.aliases or [])]
        rooms = dict(db.execute(select(Room.id, Room.name)).all())
        spoken = _placement_room_mentions(body.text, rooms, [*item_names, *(a.name for a in anchors)])
        if spoken and room.id not in spoken:
            target = next(iter(spoken))
            raise HTTPException(422, {
                "code": "room_mismatch", "spoken_room_id": target, "spoken_room_name": rooms[target],
                "selected_room_id": room.id, "selected_room_name": room.name,
                "message": f"“{rooms[target]}” dedin ama seçili oda “{room.name}”. Konum kaydedilmedi.",
            })
        room_words = spoken.get(room.id, ())
        placement = parse_placement(
            body.text, [(a.id, a.name) for a in anchors], item_names=item_names, exclude=room_words,
        )
        if placement is not None and (anchor is None or anchor.id == placement.anchor_id):
            anchor = db.get(Anchor, placement.anchor_id)
            relation = relation or placement.relation
            if placement.neighbors:
                detail["neighbors"] = placement.neighbors
        elif anchor is not None and relation is None:
            # "üstünde" seçilen çapaya aittir. Cümlede bir çapa adı geçiyorsa ilişki başkasının olabilir.
            if not find_items(body.text, [(a.id, [a.name]) for a in anchors], min_score=1.0, exclude=room_words):
                relation = parse_relation(body.text)
    if anchor is None or relation is None:
        if body.text:
            raise HTTPException(422, f"cümlede çapa veya konum ilişkisi anlaşılamadı: {body.text}")
        raise HTTPException(422, "çapa ve konum ilişkisi birlikte verilmeli")

    shelf = body.shelf_level
    if shelf is not None and anchor.shelf_levels and shelf > anchor.shelf_levels:
        raise HTTPException(422, f"raf katı en çok {anchor.shelf_levels} olabilir: {anchor.name}")
    if shelf is None and body.text and relation == Relation.inside:
        shelf = parse_shelf_level(body.text, anchor.shelf_levels)
    if shelf is not None:
        detail["shelf_level"] = shelf
    if observation_id is None:
        obs = Observation(room_id=body.room_id, source=source, status="done")
        db.add(obs)
        db.flush()
        observation_id = obs.id
    sg = Sighting(
        item_id=item_id, observation_id=observation_id, anchor_id=anchor.id, relation=Relation(relation),
        detail=detail, confidence=1.0,
    )
    db.add(sg)
    return sg


@app.post("/items/{item_id}/sightings")
def add_manual_sighting(item_id: int, body: ManualSightingIn, db: Session = Depends(get_session)):
    if not db.get(Item, item_id):
        raise HTTPException(404, "eşya yok")
    sg = _manual_sighting(db, item_id, body)
    db.commit()
    return {"id": sg.id, "anchor_id": sg.anchor_id, "relation": sg.relation}


@app.get("/items/{item_id}/sightings", response_model=list[ItemSightingOut])
def item_sightings(
    item_id: int, limit: PageLimit = 20, offset: PageOffset = 0, db: Session = Depends(get_session),
):
    if not db.get(Item, item_id):
        raise HTTPException(404, "eşya yok")
    return ui_reads.item_sightings(db, item_id, limit, offset)


@app.get("/items/{item_id}/whereabouts", response_model=WhereaboutsOut)
def whereabouts(item_id: int, db: Session = Depends(get_session)):
    item = db.get(Item, item_id)
    if not item:
        raise HTTPException(404, "eşya yok")
    last = last_seen(db, item_id)
    return WhereaboutsOut(
        item=ItemOut.model_validate(item),
        last_seen=PlaceOut.model_validate(last) if last else None,
        most_frequent=[PlaceOut.model_validate(p) for p in most_frequent(db, item_id)],
    )


# --- kitap yığınları ---
@app.get("/stacks", response_model=list[StackListOut])
def list_stacks(db: Session = Depends(get_session)):
    return ui_reads.stacks(db)


@app.delete("/stacks/{stack_id}")
def delete_stack(stack_id: int, db: Session = Depends(get_session)):
    return removal.delete_stack(db, stack_id)


@app.post("/stacks", response_model=StackOut)
def create_stack(body: StackIn, db: Session = Depends(get_session)):
    """Kitap yığını. Boş başlık ya da aynı kitap iki kez geçerse 400 (StackMember birincil anahtarı çakışırdı → 500).
    Tekrar kontrolü ve kayıtlı kitap araması name_key ile: 'İnce Memed' ve ' ince memed ' aynı kitaptır.
    'where' odasız verilirse 422, oda yoksa 404, konum anlaşılmazsa 422 döner; bütün yığın tek gözleme bağlanır."""
    seen: set[str] = set()
    for title in body.titles:
        key = name_key(title)
        if not key:
            raise HTTPException(400, "yığında boş kitap başlığı var")
        if key in seen:
            raise HTTPException(400, f"yığında aynı kitap birden çok kez geçiyor: {title.strip()}")
        seen.add(key)
    has_where = _has_where(body.where, body.room_id)
    known: dict[str, Item] = {}
    for it in db.scalars(select(Item).order_by(Item.id)):
        known.setdefault(name_key(it.name), it)
    stack = Stack(name=body.name)
    ids = []
    observation_id: int | None = None
    try:
        db.add(stack)
        db.flush()
        for pos, title in enumerate(body.titles, start=1):
            item = known.get(name_key(title))
            if item is None:
                item = Item(name=title.strip(), detector_prompt="book", aliases=[])
                db.add(item)
                db.flush()
            db.add(StackMember(stack_id=stack.id, item_id=item.id, position=pos))
            ids.append(item.id)
            if has_where:
                sg = _manual_sighting(
                    db, item.id, ManualSightingIn(room_id=body.room_id, text=body.where),
                    stack_detail={"stack_position": pos, "stack_size": len(body.titles)},
                    observation_id=observation_id,
                )
                observation_id = sg.observation_id
                sg.stack_id = stack.id
        db.commit()
    except BaseException:
        db.rollback()
        raise
    return StackOut(id=stack.id, name=stack.name, item_ids=ids)


# --- gözlemler (fotoğraf ve video) ---
def _queue_observation(
    db: Session, room_id: int, source: ObservationSource, path: str, large_model: bool,
) -> Observation:
    obs = Observation(room_id=room_id, source=source, image_path=path, large_local_model=large_model)
    db.add(obs)
    try:
        db.commit()
    except BaseException:
        db.rollback()
        Path(path).unlink(missing_ok=True)
        raise
    return _enqueue_saved_observation(db, obs)


def _enqueue_saved_observation(db: Session, obs: Observation) -> Observation:
    try:
        jobs.enqueue_observation(obs.id)
    except (RedisError, OSError) as e:
        # Hiçbir worker'ın görmeyeceği kayıt sonsuza kadar "queued" kalmasın.
        log.warning("gözlem %s kuyruğa eklenemedi (%s)", obs.id, type(e).__name__)
        message = "İş kuyruğuna ulaşılamadı. Taramayı biraz sonra yeniden dene."
        obs.set_status("failed", message)
        db.commit()
        raise HTTPException(503, message) from None
    return obs


@app.post("/observations", response_model=ObservationOut)
def upload_photo(
    room_id: int = Form(...), image: UploadFile = File(...), large_model: bool = Form(False),
    db: Session = Depends(get_session),
):
    if not db.get(Room, room_id):
        raise HTTPException(404, "oda yok")
    return _queue_observation(db, room_id, ObservationSource.photo, _save_upload(image, "observations"), large_model)


@app.post("/observations/video", response_model=ObservationOut)
def upload_video(
    room_id: int = Form(...), video: UploadFile = File(...), large_model: bool = Form(False),
    db: Session = Depends(get_session),
):
    if not db.get(Room, room_id):
        raise HTTPException(404, "oda yok")
    path = _save_video(video, "observations")
    return _queue_observation(db, room_id, ObservationSource.video, path, large_model)


@app.get("/observations", response_model=list[ObservationListOut])
def list_observations(
    limit: PageLimit = 20, offset: PageOffset = 0, room_id: int | None = None, scans_only: bool = False,
    db: Session = Depends(get_session),
):
    """Son gözlemler, en yeni önce."""
    return ui_reads.observations(db, limit, offset, room_id, scans_only)


@app.get("/observations/{obs_id}", response_model=ObservationOut)
def get_observation(obs_id: int, db: Session = Depends(get_session)):
    obs = db.get(Observation, obs_id)
    if not obs:
        raise HTTPException(404, "gözlem yok")
    return obs


@app.post("/observations/{obs_id}/retry", response_model=ObservationOut)
def retry_observation(obs_id: int, db: Session = Depends(get_session)):
    obs = db.get(Observation, obs_id, with_for_update=True)
    if obs is None:
        raise HTTPException(404, "gözlem yok")
    if not obs.can_retry_scan:
        raise HTTPException(409, {
            "code": "not_retryable", "message": "Yalnızca başarısız veya yarıda kalmış taramalar yeniden denenebilir.",
        })
    if resolve_media_path(obs.image_path, get_settings().media_dir) is None:
        raise HTTPException(409, {
            "code": "file_missing", "message": "Dosya artık yok. Fotoğrafı veya videoyu yeniden yükle.",
        })
    obs.set_status("queued")
    db.commit()
    return _enqueue_saved_observation(db, obs)


@app.delete("/observations/{obs_id}")
def delete_observation(obs_id: int, cascade: bool = False, db: Session = Depends(get_session)):
    return removal.delete_observation(db, obs_id, cascade, get_settings().media_dir)


@app.get("/observations/{obs_id}/image")
def observation_image(obs_id: int, db: Session = Depends(get_session)) -> Response:
    obs = get_observation(obs_id, db)
    if obs.source != ObservationSource.photo:
        raise HTTPException(404, "gözlem fotoğrafı yok")
    return _photo_preview(obs.image_path, "gözlem fotoğrafı", max_side=960)


@app.get("/sightings/{sighting_id}/evidence")
def sighting_evidence(sighting_id: int, db: Session = Depends(get_session)) -> FileResponse:
    sighting = db.get(Sighting, sighting_id)
    path = resolve_media_path(sighting.evidence_path, get_settings().media_dir) if sighting else None
    if path is None:
        raise HTTPException(404, "kanıt karesi yok")
    return FileResponse(path, media_type="image/jpeg", headers=IMAGE_HEADERS)


@app.delete("/sightings/{sighting_id}")
def delete_sighting(sighting_id: int, db: Session = Depends(get_session)):
    """Yanlış konumu sil: eşyanın son görüldüğü yer bir önceki kayda döner.
    Kanıt karesi de silinir. Başka bir kayıt kullanıyorsa veya referans fotoğrafıysa dosyaya dokunulmaz."""
    return removal.delete_sighting(db, sighting_id, get_settings().media_dir)


@app.get("/observations/{obs_id}/sightings", response_model=list[ObservationSightingOut])
def observation_sightings(obs_id: int, db: Session = Depends(get_session)):
    """Bu gözlemde hangi eşyanın nerede bulunduğunu göster."""
    get_observation(obs_id, db)
    return ui_reads.observation_sightings(db, obs_id)


@app.get("/observations/{obs_id}/books", response_model=list[BookCandidateOut])
def list_observation_books(obs_id: int, db: Session = Depends(get_session)):
    return observation_books.candidates(db, get_observation(obs_id, db))


@app.post("/observations/{obs_id}/books", response_model=BooksOut)
def add_observation_books(obs_id: int, body: BooksIn, db: Session = Depends(get_session)):
    return observation_books.add_books(db, obs_id, body)


# --- soru cevap ---
def _answer(request: Request, question: str, use_llm: bool = False) -> dict:
    with _short_session(request) as db:
        prepared = llm.prepare_answer(db, question, allow_quick=not use_llm)
    return llm.complete_answer(question, prepared)  # GPU veya ağ beklenirken oturum kapalı


@app.post("/ask", response_model=AskOut)
def ask(body: AskIn, request: Request):
    """Tek eşyanın yerini soran basit soruya LLM'siz hazır yanıt verilir (quick=true). use_llm=true gönderilirse
    aynı soruyu LLM yanıtlar. "Masanın üstünde ne var?" sorusu her durumda LLM'siz yanıtlanır."""
    return _answer(request, body.question, body.use_llm)


@app.post("/voice/ask", response_model=VoiceAskOut)
def voice_ask(request: Request, audio: UploadFile = File(...)):
    transcript = _transcribe_upload(audio, request)
    return {"transcript": transcript, **_answer(request, transcript)}


def _infer_voice_room(
    transcript: str, rooms: dict[int, str], anchors: list[Anchor], matched_rooms: dict[int, frozenset[int]],
) -> int:
    if len(matched_rooms) == 1:
        return next(iter(matched_rooms))

    matched_anchors = find_items(transcript, [(a.id, [a.name]) for a in anchors], min_score=1.0, longest=True)
    room_ids = {a.room_id for a in anchors if a.id in matched_anchors}
    if len(room_ids) == 1:
        return room_ids.pop()
    if len(rooms) == 1:
        return next(iter(rooms))
    raise HTTPException(422, f"hangi oda olduğu anlaşılamadı; oda seçin veya oda adını söyleyin: {transcript}")


@app.post("/voice/note", response_model=VoiceNoteOut)
def voice_note(request: Request, audio: UploadFile = File(...), room_id: int | None = Form(None)):
    transcript = _transcribe_upload(audio, request)
    with _short_session(request) as db:
        return _save_voice_note(db, transcript, room_id)


def _save_voice_note(db: Session, transcript: str, room_id: int | None) -> VoiceNoteOut:
    # Çapa sözcükleri eşya aramasına girmez: "Anahtar masanın üstünde" "masa lambası"na yazılmasın.
    # Farklı odalardaki adaş çapalar bu aşamada tek sayılır. Asıl çapayı oda belli olunca _manual_sighting seçer.
    query = select(Anchor).order_by(Anchor.id)
    if room_id is not None:
        query = query.where(Anchor.room_id == room_id)
    anchors = db.scalars(query).all()
    anchor_names = {name_key(a.name): (a.id, a.name) for a in anchors}
    items = db.scalars(select(Item)).all()
    catalog = [(it.id, [it.name, *(it.aliases or [])]) for it in items]
    rooms = dict(db.execute(select(Room.id, Room.name)).all())
    spoken = _placement_room_mentions(
        transcript, rooms, [*(a.name for a in anchors), *(n for _, names in catalog for n in names)],
    )
    room_words = frozenset().union(*spoken.values())
    placement = parse_placement(transcript, list(anchor_names.values()), exclude=room_words)
    # Yazma yolunda adın tamamı geçmeli. Kısmi eşleşme yalnızca /ask içindir.
    matched_items = find_items(
        transcript, catalog, min_score=1.0,
        exclude=room_words | placement.anchor_tokens if placement else room_words, longest=True,
    )
    if not matched_items:
        raise HTTPException(422, f"seste kayıtlı bir eşya bulunamadı: {transcript}")
    if len(matched_items) > 1:
        raise HTTPException(422, f"birden çok eşya eşleşti, hangisi olduğu belirsiz: {transcript}")
    item = db.get(Item, matched_items[0])

    # Elle bildirimle aynı oda kontrolü ve konum ayrıştırması kullanılır.
    resolved_room_id = room_id if room_id is not None else _infer_voice_room(transcript, rooms, anchors, spoken)
    sg = _manual_sighting(
        db, item.id, ManualSightingIn(room_id=resolved_room_id, text=transcript), source=ObservationSource.voice,
    )
    db.commit()
    anchor = db.get(Anchor, sg.anchor_id)
    return VoiceNoteOut(
        transcript=transcript, sighting_id=sg.id, item_id=item.id, item_name=item.name,
        room_id=resolved_room_id, anchor_id=sg.anchor_id, anchor_name=anchor.name,
        relation=sg.relation, detail=sg.detail, text=describe(sg.relation, anchor.name, sg.detail),
        title=place_title(sg.relation, anchor.name, sg.detail),
    )

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Annotated
from urllib.parse import urlparse

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from redis.exceptions import RedisError
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session, selectinload
from starlette.datastructures import Headers
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

from . import jobs, llm
from .config import get_settings
from .db import get_session, init_db
from .media import MediaReadError, render_jpeg_thumbnail, resolve_media_path
from .models import (
    Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting, Stack, StackMember,
)
from .schemas import (
    AliasList, AnchorIn, AnchorOut, AskIn, AskOut, DetectorPrompt, ItemName, ItemOut, ItemReferenceOut,
    ManualSightingIn, ObservationOut, PlaceOut, RoomIn, RoomOut, StackIn, StackOut, VoiceAskOut, VoiceNoteOut,
    WhereaboutsOut, reference_image_url,
)
from .spatial import describe
from .textmatch import find_items, name_key, parse_placement, parse_relation, parse_shelf_level
from .whereabouts import last_seen, most_frequent

log = logging.getLogger("visroom.api")

QUEUE_DOWN = "iş kuyruğuna ulaşılamadı"
LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1"})
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})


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
        if scope["type"] == "http" and scope["method"] not in SAFE_METHODS:
            headers = Headers(scope=scope)
            cross_site = headers.get("sec-fetch-site", "").strip().lower() == "cross-site"
            if cross_site or not all(map(_is_local_origin, headers.getlist("origin"))):
                response = JSONResponse({"detail": "başka bir siteden gelen istek reddedildi"}, status_code=403)
                await response(scope, receive, send)
                return
        await self.app(scope, receive, send)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    Path(get_settings().media_dir).mkdir(parents=True, exist_ok=True)
    init_db()
    yield


app = FastAPI(title="Visroom", version="0.1.0", lifespan=lifespan)
app.add_middleware(CrossSiteGuardMiddleware)
# Son eklenen en dışta çalışır. Kendi alan adını 127.0.0.1'e çözdüren site (DNS rebinding) hiçbir uca ulaşamaz.
app.add_middleware(TrustedHostMiddleware, allowed_hosts=[*sorted(LOCAL_HOSTS), "testserver"])
WEB_DIR = Path(__file__).resolve().parent.parent.parent / "web"
if not WEB_DIR.exists():  # docker içinde
    WEB_DIR = Path("/srv/web")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


ALLOWED_UPLOAD_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"})
ALLOWED_VIDEO_SUFFIXES = frozenset({".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"})
VIDEO_CONTENT_TYPES = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/webm": ".webm",
    "video/x-matroska": ".mkv",
    "video/x-msvideo": ".avi",
    "video/x-m4v": ".m4v",
}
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


# --- odalar ve çapalar ---
@app.post("/rooms", response_model=RoomOut)
def create_room(body: RoomIn, db: Session = Depends(get_session)):
    room = Room(name=body.name)
    db.add(room)
    try:
        db.commit()
    except IntegrityError:  # oda adı benzersiz
        db.rollback()
        raise HTTPException(409, f"bu adla bir oda zaten var: {body.name}") from None
    return room


@app.get("/rooms", response_model=list[RoomOut])
def list_rooms(db: Session = Depends(get_session)):
    return db.scalars(select(Room)).all()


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
    return db.scalars(select(Anchor).where(Anchor.room_id == room_id)).all()


# --- eşyalar ---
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
    Hepsi tek commit'te yazılır: konum (olmayan oda → 404, anlaşılmayan cümle → 422) ya da fotoğraf (400/413)
    hatalıysa yarım kayıt kalmaz. Gömme işi ancak commit başarılı olunca kuyruğa atılır."""
    alias_names = [a.strip() for a in aliases.split(",") if a.strip()]
    item = Item(name=name, detector_prompt=detector_prompt, aliases=alias_names)
    db.add(item)
    db.flush()
    sg = None
    if where and room_id is not None:
        sg = _manual_sighting(db, item.id, ManualSightingIn(room_id=room_id, text=where))
    ref = None
    if image is not None:
        ref = ItemReference(item_id=item.id, image_path=_save_upload(image, "references"))
        db.add(ref)
    try:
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
    return db.scalars(select(Item)).all()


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
    path = resolve_media_path(ref.image_path, get_settings().media_dir)
    if path is None:
        raise HTTPException(404, "referans fotoğrafı yok")
    try:
        data = render_jpeg_thumbnail(path, max_side=480)
    except MediaReadError:
        raise HTTPException(404, "referans fotoğrafı okunamadı") from None
    return Response(data, media_type="image/jpeg", headers=IMAGE_HEADERS)


@app.post("/items/{item_id}/references", response_model=ItemReferenceOut)
def add_reference(item_id: int, image: UploadFile = File(...), db: Session = Depends(get_session)):
    """Kayıtlı eşyaya başka açıdan referans fotoğraf ekle. Gömme işi ancak commit başarılı olunca kuyruğa atılır."""
    if not db.get(Item, item_id):
        raise HTTPException(404, "eşya yok")
    image_path = _save_upload(image, "references")
    ref = ItemReference(item_id=item_id, image_path=image_path)
    db.add(ref)
    try:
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
    if not db.get(Item, item_id):
        raise HTTPException(404, "eşya yok")
    ref = db.get(ItemReference, ref_id)
    if ref is None or ref.item_id != item_id:
        raise HTTPException(404, "referans yok")
    image_path = ref.image_path
    db.delete(ref)
    db.commit()
    Path(image_path).unlink(missing_ok=True)
    return {"deleted": ref_id}


def _manual_sighting(
    db: Session, item_id: int, body: ManualSightingIn, stack_detail: dict | None = None, *,
    source: ObservationSource = ObservationSource.manual,
) -> Sighting:
    """Elle veya sesle bildirilen konumu hazırla. İşlemi çağıran tamamlar. Oda veya çapa yoksa 404.
    Çapası ya da ilişkisi belirsiz konum hiç yazılmaz (422): yanlış konum, konum olmamasından kötüdür.
    Açıkça verilen anchor_id ve relation cümleden önceliklidir."""
    if db.get(Room, body.room_id) is None:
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
        placement = parse_placement(
            body.text, [(a.id, a.name) for a in anchors], item_names=[item.name, *(item.aliases or [])],
        )
        if placement is not None and (anchor is None or anchor.id == placement.anchor_id):
            anchor = db.get(Anchor, placement.anchor_id)
            relation = relation or placement.relation
            if placement.neighbors:
                detail["neighbors"] = placement.neighbors
        elif anchor is not None and relation is None:
            # "üstünde" seçilen çapaya aittir. Cümlede bir çapa adı geçiyorsa ilişki başkasının olabilir.
            if not find_items(body.text, [(a.id, [a.name]) for a in anchors], min_score=1.0):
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
    obs = Observation(room_id=body.room_id, source=source, status="done")
    db.add(obs)
    db.flush()
    sg = Sighting(
        item_id=item_id, observation_id=obs.id, anchor_id=anchor.id, relation=Relation(relation),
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
@app.post("/stacks", response_model=StackOut)
def create_stack(body: StackIn, db: Session = Depends(get_session)):
    """Kitap yığını. Boş başlık ya da aynı kitap iki kez geçerse 400 (StackMember birincil anahtarı çakışırdı → 500).
    Tekrar kontrolü ve kayıtlı kitap araması name_key ile: 'İnce Memed' ve ' ince memed ' aynı kitaptır.
    'where' verilip oda yoksa 404, konum anlaşılmazsa 422 döner; tek commit olduğundan yarım yığın kalmaz."""
    seen: set[str] = set()
    for title in body.titles:
        key = name_key(title)
        if not key:
            raise HTTPException(400, "yığında boş kitap başlığı var")
        if key in seen:
            raise HTTPException(400, f"yığında aynı kitap birden çok kez geçiyor: {title.strip()}")
        seen.add(key)
    known: dict[str, Item] = {}
    for it in db.scalars(select(Item).order_by(Item.id)):
        known.setdefault(name_key(it.name), it)
    stack = Stack(name=body.name)
    db.add(stack)
    db.flush()
    ids = []
    for pos, title in enumerate(body.titles, start=1):
        item = known.get(name_key(title))
        if item is None:
            item = Item(name=title.strip(), detector_prompt="book", aliases=[])
            db.add(item)
            db.flush()
        db.add(StackMember(stack_id=stack.id, item_id=item.id, position=pos))
        ids.append(item.id)
        if body.where and body.room_id is not None:
            sg = _manual_sighting(
                db, item.id, ManualSightingIn(room_id=body.room_id, text=body.where),
                stack_detail={"stack_position": pos, "stack_size": len(body.titles)},
            )
            sg.stack_id = stack.id
    db.commit()
    return StackOut(id=stack.id, name=stack.name, item_ids=ids)


# --- gözlemler (fotoğraf ve video) ---
def _queue_observation(db: Session, room_id: int, source: ObservationSource, path: str) -> Observation:
    obs = Observation(room_id=room_id, source=source, image_path=path)
    db.add(obs)
    try:
        db.commit()
    except BaseException:
        db.rollback()
        Path(path).unlink(missing_ok=True)
        raise
    try:
        jobs.enqueue_observation(obs.id)
    except RedisError as e:
        # Hiçbir worker'ın görmeyeceği kayıt sonsuza kadar "queued" kalmasın.
        log.warning("gözlem %s kuyruğa eklenemedi (%s)", obs.id, type(e).__name__)
        obs.status, obs.error = "failed", "İş kuyruğuna ulaşılamadı, dosya işlenmedi. Yeniden yükleyin."
        db.commit()
        raise HTTPException(503, f"{QUEUE_DOWN}; biraz sonra yeniden yükleyin") from None
    return obs


@app.post("/observations", response_model=ObservationOut)
def upload_photo(room_id: int = Form(...), image: UploadFile = File(...), db: Session = Depends(get_session)):
    if not db.get(Room, room_id):
        raise HTTPException(404, "oda yok")
    return _queue_observation(db, room_id, ObservationSource.photo, _save_upload(image, "observations"))


@app.post("/observations/video", response_model=ObservationOut)
def upload_video(room_id: int = Form(...), video: UploadFile = File(...), db: Session = Depends(get_session)):
    if not db.get(Room, room_id):
        raise HTTPException(404, "oda yok")
    path = _save_upload(
        video, "observations", ALLOWED_VIDEO_SUFFIXES, VIDEO_CONTENT_TYPES,
        max_bytes=get_settings().video_max_upload_bytes,
    )
    return _queue_observation(db, room_id, ObservationSource.video, path)


@app.get("/observations/{obs_id}", response_model=ObservationOut)
def get_observation(obs_id: int, db: Session = Depends(get_session)):
    obs = db.get(Observation, obs_id)
    if not obs:
        raise HTTPException(404, "gözlem yok")
    return obs


@app.get("/sightings/{sighting_id}/evidence")
def sighting_evidence(sighting_id: int, db: Session = Depends(get_session)) -> FileResponse:
    sighting = db.get(Sighting, sighting_id)
    path = resolve_media_path(sighting.evidence_path, get_settings().media_dir) if sighting else None
    if path is None:
        raise HTTPException(404, "kanıt karesi yok")
    return FileResponse(path, media_type="image/jpeg", headers=IMAGE_HEADERS)


@app.get("/observations/{obs_id}/sightings")
def observation_sightings(obs_id: int, db: Session = Depends(get_session)):
    """Bu gözlemde hangi eşyanın nerede bulunduğunu göster."""
    rows = db.scalars(
        select(Sighting).where(Sighting.observation_id == obs_id)
        .options(selectinload(Sighting.item), selectinload(Sighting.anchor))
    ).all()
    return [
        {
            "sighting_id": s.id,
            "evidence_url": f"/sightings/{s.id}/evidence" if s.evidence_path else None,
            "item": s.item.name,
            "anchor": s.anchor.name if s.anchor else None,
            "relation": s.relation,
            "detail": s.detail,
            "text": describe(s.relation, s.anchor.name if s.anchor else None, s.detail),
            "confidence": round(s.confidence, 3),
            "bbox": [round(v) for v in s.bbox] if s.bbox else None,
        }
        for s in rows
    ]


# --- soru cevap ---
def _answer(request: Request, question: str) -> dict:
    with _short_session(request) as db:
        prepared = llm.prepare_answer(db, question)
    return llm.complete_answer(question, prepared)  # GPU veya ağ beklenirken oturum kapalı


@app.post("/ask", response_model=AskOut)
def ask(body: AskIn, request: Request):
    return _answer(request, body.question)


@app.post("/voice/ask", response_model=VoiceAskOut)
def voice_ask(request: Request, audio: UploadFile = File(...)):
    transcript = _transcribe_upload(audio, request)
    return {"transcript": transcript, **_answer(request, transcript)}


def _infer_voice_room(db: Session, transcript: str) -> int:
    rooms = db.scalars(select(Room)).all()
    matched_rooms = find_items(transcript, [(r.id, [r.name]) for r in rooms], min_score=1.0, longest=True)
    if len(matched_rooms) == 1:
        return matched_rooms[0]

    anchors = db.scalars(select(Anchor)).all()
    matched_anchors = find_items(transcript, [(a.id, [a.name]) for a in anchors], min_score=1.0, longest=True)
    room_ids = {a.room_id for a in anchors if a.id in matched_anchors}
    if len(room_ids) == 1:
        return room_ids.pop()
    if len(rooms) == 1:
        return rooms[0].id
    raise HTTPException(422, f"hangi oda olduğu anlaşılamadı; oda seçin veya oda adını söyleyin: {transcript}")


@app.post("/voice/note", response_model=VoiceNoteOut)
def voice_note(request: Request, audio: UploadFile = File(...), room_id: int | None = Form(None)):
    transcript = _transcribe_upload(audio, request)
    with _short_session(request) as db:
        return _save_voice_note(db, transcript, room_id)


def _save_voice_note(db: Session, transcript: str, room_id: int | None) -> VoiceNoteOut:
    # Çapa sözcükleri eşya aramasına girmez: "Anahtar masanın üstünde" "masa lambası"na yazılmasın.
    # Farklı odalardaki adaş çapalar bu aşamada tek sayılır. Asıl çapayı oda belli olunca _manual_sighting seçer.
    anchors = select(Anchor).order_by(Anchor.id)
    if room_id is not None:
        anchors = anchors.where(Anchor.room_id == room_id)
    anchor_names = {name_key(a.name): (a.id, a.name) for a in db.scalars(anchors)}
    placement = parse_placement(transcript, list(anchor_names.values()))
    items = db.scalars(select(Item)).all()
    # Yazma yolunda adın tamamı geçmeli. Kısmi eşleşme yalnızca /ask içindir.
    matched_items = find_items(
        transcript, [(it.id, [it.name, *(it.aliases or [])]) for it in items], min_score=1.0,
        exclude=placement.anchor_tokens if placement else (), longest=True,
    )
    if not matched_items:
        raise HTTPException(422, f"seste kayıtlı bir eşya bulunamadı: {transcript}")
    if len(matched_items) > 1:
        raise HTTPException(422, f"birden çok eşya eşleşti, hangisi olduğu belirsiz: {transcript}")
    item = db.get(Item, matched_items[0])

    # Elle bildirimle aynı oda kontrolü ve konum ayrıştırması kullanılır.
    resolved_room_id = room_id if room_id is not None else _infer_voice_room(db, transcript)
    sg = _manual_sighting(
        db, item.id, ManualSightingIn(room_id=resolved_room_id, text=transcript), source=ObservationSource.voice,
    )
    db.commit()
    anchor = db.get(Anchor, sg.anchor_id)
    return VoiceNoteOut(
        transcript=transcript, sighting_id=sg.id, item_id=item.id, item_name=item.name,
        room_id=resolved_room_id, anchor_id=sg.anchor_id, anchor_name=anchor.name,
        relation=sg.relation, detail=sg.detail, text=describe(sg.relation, anchor.name, sg.detail),
    )

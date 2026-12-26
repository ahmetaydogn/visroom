"""Kullanıcının seçtiği önerileri tek işlemde odaya dönüştür."""

import hashlib
import logging
import secrets
import shutil
import uuid
from io import BytesIO
from pathlib import Path

from fastapi import HTTPException
from PIL import Image
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from . import jobs
from .config import get_settings
from .drafts import Draft, DraftFiles, Suggestion
from .kinds import anchor_entries, can_add_anchor
from .media import frames_file, open_media_image
from .models import Anchor, Item, ItemReference, Observation, ObservationSource, Room
from .reference_files import reference_groups
from .schemas import SetupConfirmation, SetupItem
from .textmatch import name_key, prompt_list

log = logging.getLogger(__name__)
PADDING = 0.12
ANCHOR_MAX_SIDE = 1280


def padded_crop(image: Image.Image, suggestion: Suggestion) -> Image.Image:
    x1, y1, x2, y2 = suggestion.bbox
    dx, dy = PADDING * (x2 - x1), PADDING * (y2 - y1)
    return image.crop((max(0, round(x1 - dx)), max(0, round(y1 - dy)),
                       min(image.width, round(x2 + dx)), min(image.height, round(y2 + dy))))


def preview(files: DraftFiles, draft: Draft, key: str) -> bytes:
    suggestion = next((s for s in draft.suggestions if s.key == key), None)
    if suggestion is None:
        raise HTTPException(404, "Öneri bulunamadı.")
    with open_media_image(files.file(draft.photos[suggestion.photo_index].filename)) as image:
        crop = padded_crop(image, suggestion)
    crop.thumbnail((320, 320), Image.Resampling.LANCZOS)
    stream = BytesIO()
    crop.save(stream, "JPEG", quality=85)
    return stream.getvalue()


def _invalid(field: str, message: str):
    raise HTTPException(422, {"field": field, "message": message})


def _validate(draft: Draft, body: SetupConfirmation) -> dict[str, Suggestion]:
    if draft.status != "done":
        raise HTTPException(409, "Öneriler hazır değil.")
    if body.room_id != draft.room_id or (body.room_id is None) == (body.room_name is None):
        _invalid("room_id" if body.room_id or draft.room_id else "room_name", "Taslağın odasını kontrol et.")
    if body.room_id is None and not body.anchors:
        _invalid("anchors", "Yeni oda için en az bir mobilya seç.")
    by_key = {s.key: s for s in draft.suggestions}
    keys, anchor_names, item_names = set(), set(), set()
    for group, selections in (("anchors", body.anchors), ("items", body.items)):
        for index, selection in enumerate(selections):
            row = f"{group}.{index}"
            s = by_key.get(selection.key)
            if not s or s.category + "s" != group or s.key in keys:
                _invalid(f"{row}.key", "Öneri bulunamadı veya iki kez seçildi.")
            keys.add(s.key)
            if isinstance(selection, SetupItem) and selection.item_id is not None:
                if not any(item.id == selection.item_id for item in s.similar_items):
                    _invalid(f"{row}.item_id", "Bu önerinin benzerleri arasından bir eşya seç.")
                continue
            name = name_key(selection.name)
            if not name or (group == "items" and name in (anchor_names | item_names)):
                _invalid(f"{row}.name", "Seçtiklerine farklı adlar ver.")
            (anchor_names if group == "anchors" else item_names).add(name)
    return by_key


def _room(db: Session, body: SetupConfirmation) -> Room:
    if body.room_id is not None:
        room = db.get(Room, body.room_id, with_for_update=True)
        if not room:
            raise HTTPException(404, "Oda bulunamadı.")
        return room
    key = name_key(body.room_name)
    if any(name_key(n) == key for n in db.scalars(select(Room.name))):
        raise HTTPException(409, "bu adla bir oda zaten var")
    room = Room(name=body.room_name)
    db.add(room)
    db.flush()
    return room


def _new_file(root: Path, folder: str, suffix: str, created: list[Path]):
    directory = root / folder
    directory.mkdir(exist_ok=True)
    if directory.resolve() != directory:
        raise OSError("Geçersiz medya dizini")
    path = directory / (uuid.uuid4().hex + suffix)
    out = path.open("xb")
    created.append(path)
    return out


def _anchor_jpeg(image: Image.Image) -> tuple[bytes, float, tuple[int, int]]:
    side = max(image.size)
    scale = min(1.0, ANCHOR_MAX_SIDE / side)
    frame = (
        image if scale == 1.0 else
        image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                     Image.Resampling.LANCZOS)
    )
    try:
        stream = BytesIO()
        frame.save(stream, "JPEG", quality=90)
        return stream.getvalue(), scale, frame.size
    finally:
        if frame is not image:
            frame.close()


def _prepare(db: Session, files: DraftFiles, draft: Draft, body: SetupConfirmation, created: list[Path]):
    suggestions = _validate(draft, body)
    room = _room(db, body)
    anchors, items, references, observations = [], [], [], []
    existing_rows = db.execute(
        select(Anchor.name, Anchor.detector_prompt, Anchor.image_path).where(Anchor.room_id == room.id)
    ).all()
    occupied = anchor_entries(tuple((prompt, bool(path and path.strip())) for _, prompt, path in existing_rows))
    anchor_names = {name_key(name) for name, _, _ in existing_rows}
    twin_active = get_settings().twin_anchors_active
    anchor_targets = []
    for index, row in enumerate(body.anchors):
        suggestion = suggestions[row.key]
        prompt = suggestion.detector_prompt
        if not can_add_anchor(suggestion.type, prompt, occupied, twin_anchors_active=twin_active):
            raise HTTPException(409, {"field": "anchors", "message": "Bu tür bir mobilya odaya zaten eklendi."})
        key = name_key(row.name)
        if key in anchor_names:
            raise HTTPException(409, {
                "field": f"anchors.{index}.name",
                "message": "Bu odada aynı adlı bir mobilya var. Farklı bir ad yaz.",
            })
        occupied.append((frozenset(prompt_list(prompt)), True))
        anchor_names.add(key)
        anchor = Anchor(room_id=room.id, name=row.name, detector_prompt=prompt, shelf_levels=row.shelf_levels)
        anchors.append(anchor)
        anchor_targets.append((row.key, anchor))
    db.add_all(anchors)
    # Aynı eşyaya birden çok kesit gelebilir. Hedefleri bir kez ve sabit sırada
    # kilitle. Onay tamamlanana kadar eşya başka bir işlemde silinemesin.
    ids = {row.item_id for row in body.items if row.item_id is not None}
    existing = {}
    if ids:
        query = select(Item).where(Item.id.in_(ids)).order_by(Item.id).with_for_update()
        existing = {item.id: item for item in db.scalars(query)}
    targets = {}
    for index, row in enumerate(body.items):
        if row.item_id is None:
            item = Item(name=row.name, detector_prompt=suggestions[row.key].detector_prompt)
            items.append(item)
        else:
            item = existing.get(row.item_id)
            if item is None:
                raise HTTPException(409, {
                    "field": f"items.{index}.item_id",
                    "message": "Bu eşya silinmiş. Başka bir eşya seç veya yeni eşya ekle.",
                })
        targets[row.key] = item
    db.add_all(items)
    db.flush()

    # Kilit altındaki eski dosyaları ve bu onayda eklenen kesitleri birlikte denetle.
    digests = {item_id: set(reference_groups(db, item_id, files.root)) for item_id in existing}
    # Kesit veya mobilya karesi gereken her fotoğrafı ya da video karesini yalnızca bir kez çöz.
    for index, photo in enumerate(draft.photos):
        photo_anchors = [(anchor, suggestions[key]) for key, anchor in anchor_targets
                         if suggestions[key].photo_index == index]
        crops = [(item, suggestions[key]) for key, item in targets.items() if suggestions[key].photo_index == index]
        if photo_anchors or crops:
            with open_media_image(files.file(photo.filename)) as image:
                if photo_anchors:
                    data, scale, (fw, fh) = _anchor_jpeg(image)
                    for anchor, suggestion in photo_anchors:
                        with _new_file(files.root, "anchors", ".jpg", created) as out:
                            out.write(data)
                        x1, y1, x2, y2 = suggestion.bbox
                        anchor.image_path = out.name
                        anchor.bbox = [
                            min(fw, max(0.0, x1 * scale)), min(fh, max(0.0, y1 * scale)),
                            min(fw, max(0.0, x2 * scale)), min(fh, max(0.0, y2 * scale)),
                        ]
                for item, suggestion in crops:
                    stream = BytesIO()
                    with padded_crop(image, suggestion) as crop:
                        crop.save(stream, "JPEG", quality=95)
                    digest = hashlib.sha256(stream.getbuffer()).digest()
                    seen = digests.setdefault(item.id, set())
                    if digest in seen:
                        continue
                    seen.add(digest)
                    with _new_file(files.root, "references", ".jpg", created) as out:
                        out.write(stream.getbuffer())
                    references.append(ItemReference(item_id=item.id, image_path=out.name))
    # Tarama için çekim bilgilerini koruyan özgün dosyaları kopyala. Video tek gözlemde oylanır.
    if body.scan:
        kind = ObservationSource.video if draft.video else ObservationSource.photo
        filenames = [draft.video] if draft.video else [p.filename for p in draft.photos]
        for filename in filenames:
            source = files.file(filename)
            with source.open("rb") as raw, _new_file(files.root, "observations", source.suffix, created) as out:
                shutil.copyfileobj(raw, out)
            frames = frames_file(source)
            if draft.video and frames.is_file():  # Tarama aynı kareleri kullanır, videoyu yeniden çözmez.
                target = frames_file(Path(out.name))
                created.append(target)
                shutil.copyfile(frames, target)
            observations.append(Observation(
                room_id=room.id, source=kind, image_path=out.name, large_local_model=body.large_model,
            ))
    db.add_all([*references, *observations])
    db.flush()
    return {"room_id": room.id, "anchor_ids": [a.id for a in anchors], "item_ids": [i.id for i in items],
            "reference_ids": [ref.id for ref in references], "observation_ids": [o.id for o in observations]}


def confirm_setup(db: Session, files: DraftFiles, draft: Draft, body: SetupConfirmation) -> dict:
    created = []
    queued = []
    try:
        result = _prepare(db, files, draft, body, created)
        # Commit sonrasında kuyruk hatasını silme işlemiyle telafi etmek yarışa açıktır.
        # Worker işlem kilidini geçince ya tüm satırları görür ya da hiçbirini bulamaz.
        key = secrets.randbits(63)
        jobs.setup_barrier(db, key)
        try:
            queued = jobs.enqueue_setup(result["reference_ids"], result["observation_ids"], key)
        except Exception as exc:
            raise HTTPException(503, "iş kuyruğuna ulaşılamadı") from exc
        db.commit()
        return result
    except BaseException as exc:
        try:
            db.rollback()
        finally:
            for path in created:
                try:
                    path.unlink(missing_ok=True)
                except OSError:
                    log.warning("Geri alınan oda dosyası temizlenemedi", exc_info=True)
            for job in queued:
                jobs.cancel_job(job)
        if isinstance(exc, IntegrityError):
            raise HTTPException(409, "Kayıt başka bir işlemle çakıştı.") from None
        if isinstance(exc, (OSError, SQLAlchemyError, ValueError, RuntimeError)):
            log.exception("Oda kurulumu geri alındı")
            raise HTTPException(500, "Oda kaydedilemedi. Taslağı yeniden onaylayabilirsin.") from None
        raise

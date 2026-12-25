"""Kayıtları yabancı anahtar sırasıyla tek işlemde sil, sahipsiz medyayı commit sonrasında kaldır."""

import logging
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import ColumnElement, delete, func, select, union_all, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from .media import frames_file, resolve_media_path
from .models import (
    ACTIVE_STATUSES, Anchor, Item, ItemReference, Observation, Room, Sighting, Stack, StackMember, is_stalled,
)
from .reference_files import reference_groups
from .textmatch import book_prompt, name_key

log = logging.getLogger("visroom.api")


@dataclass
class _Media:
    paths: set[str | None] = field(default_factory=set)
    references: set[str] = field(default_factory=set)


def _remove_unused_files(db: Session, media: _Media, media_dir: str) -> None:
    """Referans dizininde yalnızca bu işlemde silinen referansların dosyalarına dokun."""
    try:
        references = (Path(media_dir) / "references").resolve()
        candidates = {
            path for raw in media.paths
            if (path := resolve_media_path(raw, media_dir)) and not path.is_relative_to(references)
        }
        candidates.update(path for raw in media.references if (path := resolve_media_path(raw, media_dir)))
        if not candidates:
            return

        # Aynı dosyaya farklı yazılan yollar ve bağlantılar da işaret edebilir.
        columns = (Sighting.evidence_path, Observation.image_path, ItemReference.image_path, Anchor.image_path)
        remaining = union_all(*(select(col).where(col.is_not(None)) for col in columns))
        for raw in db.scalars(remaining):
            candidates.discard(resolve_media_path(raw, media_dir))
            if not candidates:
                return
    except (SQLAlchemyError, OSError, RuntimeError, ValueError) as e:
        # Kayıtlar kalıcı olarak silindi. Paylaşım doğrulanamıyorsa hiçbir dosyayı kaldırma.
        log.warning("medya dosyaları denetlenemedi (%s)", type(e).__name__)
        return

    for path in candidates:
        if resolve_media_path(str(path), media_dir) != path:
            continue
        try:
            path.unlink(missing_ok=True)
            frames_file(path).unlink(missing_ok=True)  # Taranmadan silinen videonun hazır kareleri
        except OSError as e:
            log.warning("silinen kaydın dosyası kaldırılamadı (%s)", type(e).__name__)


@contextmanager
def _deletion(db: Session, media_dir: str | None = None) -> Iterator[_Media]:
    media = _Media()
    try:
        yield media
        db.commit()
    except IntegrityError:
        db.rollback()
        raise HTTPException(409, "bağlı kayıtlar değişti, silmeyi yeniden deneyin") from None
    except Exception:
        db.rollback()
        raise
    if media_dir is not None and (media.paths or media.references):
        _remove_unused_files(db, media, media_dir)


def _require(db: Session, model: type, row_id: int, label: str) -> None:
    # Sayım ile silme arasında hedefe yeni bir yabancı anahtar bağlanmasın.
    if db.scalar(select(model.id).where(model.id == row_id).with_for_update()) is None:
        raise HTTPException(404, f"{label} yok")


def _check_scan(db: Session, observation_id: int | None = None) -> None:
    query = select(Observation.status, Observation.created_at, Observation.status_at).where(
        Observation.status.in_(ACTIVE_STATUSES)
    )
    if observation_id is not None:
        query = query.where(Observation.id == observation_id)
    if any(not is_stalled(*row) for row in db.execute(query)):
        raise HTTPException(409, {
            "code": "scan_active", "message": "Tarama sürüyor. Tamamlandıktan sonra yeniden deneyin.",
        })


def _check_dependents(db: Session, **conditions: ColumnElement[bool]) -> None:
    totals = [
        select(func.count()).where(condition).scalar_subquery().label(name)
        for name, condition in conditions.items()
    ]
    row = db.execute(select(*totals)).mappings().one()
    counts = {name: count for name, count in row.items() if count}
    if counts:
        raise HTTPException(409, {
            "code": "has_dependents", "message": "Bağlı kayıtlar var. Birlikte silmek için cascade=true gönderin.",
            "counts": counts,
        })


def _delete_sightings(db: Session, media: _Media, condition: ColumnElement[bool]) -> None:
    media.paths.update(db.scalars(delete(Sighting).where(condition).returning(Sighting.evidence_path)))


def delete_room(db: Session, room_id: int, cascade: bool, media_dir: str) -> dict[str, int]:
    with _deletion(db, media_dir) as media:
        _require(db, Room, room_id, "oda")
        _check_scan(db)
        anchors = Anchor.room_id == room_id
        observations = Observation.room_id == room_id
        # Gözlemin ve çapanın odaları farklı olabilir. İki yoldan da bağlı konumu bir kez say.
        sightings = Sighting.anchor_id.in_(select(Anchor.id).where(anchors)) | Sighting.observation_id.in_(
            select(Observation.id).where(observations)
        )
        if cascade:
            _delete_sightings(db, media, sightings)
            media.paths.update(db.scalars(delete(Observation).where(observations).returning(Observation.image_path)))
            media.paths.update(db.scalars(delete(Anchor).where(anchors).returning(Anchor.image_path)))
        else:
            _check_dependents(db, anchors=anchors, observations=observations, sightings=sightings)
        db.execute(delete(Room).where(Room.id == room_id))
    return {"deleted": room_id}


def delete_anchor(db: Session, anchor_id: int, cascade: bool, media_dir: str) -> dict[str, int]:
    with _deletion(db, media_dir) as media:
        _require(db, Anchor, anchor_id, "çapa")
        _check_scan(db)
        sightings = Sighting.anchor_id == anchor_id
        if cascade:
            _delete_sightings(db, media, sightings)
        else:
            _check_dependents(db, sightings=sightings)
        media.paths.update(db.scalars(delete(Anchor).where(Anchor.id == anchor_id).returning(Anchor.image_path)))
    return {"deleted": anchor_id}


def delete_observation(db: Session, obs_id: int, cascade: bool, media_dir: str) -> dict[str, int]:
    with _deletion(db, media_dir) as media:
        _require(db, Observation, obs_id, "gözlem")
        _check_scan(db, obs_id)
        sightings = Sighting.observation_id == obs_id
        if cascade:
            _delete_sightings(db, media, sightings)
        else:
            _check_dependents(db, sightings=sightings)
        target = delete(Observation).where(Observation.id == obs_id)
        media.paths.update(db.scalars(target.returning(Observation.image_path)))
    return {"deleted": obs_id}


def _delete_stacks(db: Session, stack_ids: set[int]) -> None:
    # Konum geçmişi ve o andaki sıra bilgisi korunur.
    db.execute(update(Sighting).where(Sighting.stack_id.in_(stack_ids)).values(stack_id=None))
    db.execute(delete(StackMember).where(StackMember.stack_id.in_(stack_ids)))
    db.execute(delete(Stack).where(Stack.id.in_(stack_ids)))


def delete_stack(db: Session, stack_id: int) -> dict[str, int]:
    with _deletion(db):
        _require(db, Stack, stack_id, "yığın")
        _check_scan(db)
        _delete_stacks(db, {stack_id})
    return {"deleted": stack_id}


def _remove_memberships(db: Session, item_id: int, into: int | None = None) -> None:
    # Aynı yığından eşzamanlı kitap silinirse sıra numaralarını sırayla güncelle.
    affected = select(StackMember.stack_id).where(StackMember.item_id == item_id)
    stack_ids = set(db.scalars(select(Stack.id).where(Stack.id.in_(affected)).order_by(Stack.id).with_for_update()))
    if not stack_ids:
        return
    if into is not None:
        # Hedefin zaten olduğu yığında onun sırasını koru. Diğerlerinde kaynağın yerini al.
        occupied = set(db.scalars(select(StackMember.stack_id).where(StackMember.item_id == into)))
        transfer = stack_ids - occupied
        if transfer:
            rows = select(StackMember).where(StackMember.item_id == item_id, StackMember.stack_id.in_(transfer))
            for row in db.scalars(rows):
                row.item_id = into
            db.flush()
    db.execute(delete(StackMember).where(StackMember.item_id == item_id))
    members = select(StackMember).where(StackMember.stack_id.in_(stack_ids)).order_by(
        StackMember.stack_id, StackMember.position, StackMember.item_id,
    )
    positions = Counter()
    for member in db.scalars(members):
        positions[member.stack_id] += 1
        member.position = positions[member.stack_id]
    if empty := stack_ids.difference(positions):
        _delete_stacks(db, empty)


def delete_item(db: Session, item_id: int, cascade: bool, media_dir: str) -> dict[str, int]:
    with _deletion(db, media_dir) as media:
        _require(db, Item, item_id, "eşya")
        _check_scan(db)
        sightings = Sighting.item_id == item_id
        references = ItemReference.item_id == item_id
        if cascade:
            # Yığın silmeyle aynı kilit sırası için önce yığınlara, sonra konumlara dokun.
            _remove_memberships(db, item_id)
            _delete_sightings(db, media, sightings)
            refs = delete(ItemReference).where(references).returning(ItemReference.image_path)
            media.references.update(db.scalars(refs))
        else:
            _check_dependents(db, sightings=sightings, references=references, stacks=StackMember.item_id == item_id)
        db.execute(delete(Item).where(Item.id == item_id))
    return {"deleted": item_id}


def delete_sighting(db: Session, sighting_id: int, media_dir: str) -> dict[str, int]:
    with _deletion(db, media_dir) as media:
        _require(db, Sighting, sighting_id, "konum kaydı")
        _delete_sightings(db, media, Sighting.id == sighting_id)
    return {"deleted": sighting_id}


def delete_reference(db: Session, item_id: int, ref_id: int, media_dir: str) -> dict[str, int]:
    with _deletion(db, media_dir) as media:
        _require(db, Item, item_id, "eşya")
        owned = delete(ItemReference).where(ItemReference.id == ref_id, ItemReference.item_id == item_id)
        path = db.scalar(owned.returning(ItemReference.image_path))
        if path is None:
            raise HTTPException(404, "referans yok")
        media.references.add(path)
    return {"deleted": ref_id}


def _deduplicate(db: Session, item_id: int, media_dir: str, media: _Media | None) -> list[tuple[int, int]]:
    """Silinecek ve korunacak referans çiftlerini bul. Dosya temizliği işlem sonunu bekler."""
    groups = reference_groups(db, item_id, media_dir, lock=media is not None)
    pairs = [(extra, ids[0]) for ids in groups.values() for extra in ids[1:]]
    if pairs and media is not None:
        extras = [extra for extra, _ in pairs]
        removed = delete(ItemReference).where(ItemReference.id.in_(extras)).returning(ItemReference.image_path)
        media.references.update(db.scalars(removed))
    return pairs


def deduplicate_references(db: Session, media_dir: str, *, dry_run: bool) -> list[tuple[int, int, int]]:
    """Her eşyayı ayrı karşılaştır. Önizlemede satır kilidi alma ve yazma."""
    result = []
    with nullcontext() if dry_run else _deletion(db, media_dir) as media:
        _check_scan(db)
        multiple = select(ItemReference.item_id).group_by(ItemReference.item_id).having(func.count() > 1)
        items = select(Item.id).where(Item.id.in_(multiple)).order_by(Item.id)
        if not dry_run:
            items = items.with_for_update()
        for item_id in db.scalars(items):
            for extra, kept in _deduplicate(db, item_id, media_dir, media):
                result.append((item_id, extra, kept))
    return result


def _merge_sightings(db: Session, source: int, target: int, media: _Media) -> None:
    # Yalnızca ortak gözlemler çakışır. Güven eşitse hedefi, ardından küçük kimliği koru.
    common = (
        select(Sighting.observation_id).where(Sighting.item_id.in_([source, target]))
        .group_by(Sighting.observation_id).having(func.count(func.distinct(Sighting.item_id)) == 2)
    )
    conflicts = (
        select(Sighting.id, Sighting.observation_id)
        .where(Sighting.item_id.in_([source, target]), Sighting.observation_id.in_(common))
        .order_by(Sighting.observation_id, Sighting.confidence.desc(), (Sighting.item_id == target).desc(), Sighting.id)
        .with_for_update()
    )
    seen, extras = set(), []
    for sighting_id, observation_id in db.execute(conflicts):
        if observation_id in seen:
            extras.append(sighting_id)
        seen.add(observation_id)
    if extras:
        _delete_sightings(db, media, Sighting.id.in_(extras))
    db.execute(update(Sighting).where(Sighting.item_id == source).values(item_id=target))


def merge_item(db: Session, item_id: int, into: int, media_dir: str) -> Item:
    if item_id == into:
        raise HTTPException(422, "Bir eşya kendisiyle birleştirilemez.")
    with _deletion(db, media_dir) as media:
        query = select(Item).where(Item.id.in_([item_id, into])).order_by(Item.id).with_for_update()
        items = {item.id: item for item in db.scalars(query)}
        if len(items) != 2:
            raise HTTPException(404, "eşya yok")
        _check_scan(db)
        source, target = items[item_id], items[into]
        stacked = set(db.scalars(select(StackMember.item_id).where(StackMember.item_id.in_(items))))
        books = {i for i, item in items.items() if i in stacked or book_prompt(item.detector_prompt)}
        if len(books) == 1:
            raise HTTPException(422, "Kitap yalnızca başka bir kitapla birleştirilebilir.")

        names = {}
        target_key = name_key(target.name)
        for name in [*target.aliases, source.name, *source.aliases]:
            key = name_key(name)
            if key and key != target_key:
                names.setdefault(key, name)
        target.aliases = list(names.values())
        _remove_memberships(db, item_id, into)
        _merge_sightings(db, item_id, into, media)
        db.execute(update(ItemReference).where(ItemReference.item_id == item_id).values(item_id=into))
        _deduplicate(db, into, media_dir, media)
        db.execute(delete(Item).where(Item.id == item_id))
    return target

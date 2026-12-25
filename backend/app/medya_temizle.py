"""Saklama süresi dolan yerel medyayı konum geçmişini bozmadan temizle."""

import argparse
import logging
import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, load_only

from .config import get_settings
from .db import SessionLocal
from .drafts import cleanup_drafts
from .media import resolve_media_path
from .models import ACTIVE_STATUSES, Anchor, ItemReference, Observation, Sighting

log = logging.getLogger(__name__)

ORPHAN_FOLDERS = ("voice", "evidence")  # yarıda kesilen işlerin dosya bırakabildiği klasörler, başkasına bakılmaz
ORPHAN_MIN_AGE = 3600  # sn: worker kanıtı commit'ten önce yazar, süren bir işin dosyası sahipsiz sanılmasın


@dataclass
class CleanupReport:
    """Önizlemede adayları, gerçek çalışmada başarıyla temizlenenleri sayar."""

    files: int = 0
    total_bytes: int = 0
    observations: int = 0
    sightings: int = 0
    errors: int = 0
    missing_paths: int = 0  # dosyası diskte kalmadığı için boşaltılan kayıt yolları
    orphan_files: int = 0
    orphan_bytes: int = 0
    drafts: int = 0


def _utc(value: datetime) -> datetime:
    # SQLite saat dilimi bilgisini saklamaz.
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _clear_path(row: Observation | Sighting) -> None:
    if isinstance(row, Observation):
        row.image_path = None
    else:
        row.evidence_path = None


def _is_missing(raw_path: str | None, media_dir: str | Path) -> bool:
    """Medya klasörünün içini gösteren ama dosyası kalmamış yol. Klasörün kendisi yoksa, yol dışarıyı gösteriyorsa
    veya disk okunamıyorsa False: yanlış MEDIA_DIR ile çalıştırılan komut geçerli yolları silmesin."""
    if not raw_path:
        return False
    try:
        root = Path(media_dir).resolve(strict=True)
        path = Path(raw_path).resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    if (not path.is_relative_to(root) or path.is_relative_to(root / "references")
            or path.is_relative_to(root / "anchors") or path.is_relative_to(root / "setup")):
        return False
    try:
        path.stat()
    except FileNotFoundError:
        return True
    except (OSError, ValueError):
        return False
    return False


def _clean_expired(
    session: Session, report: CleanupReport, *, media_dir: str | Path, cutoff: datetime, dry_run: bool,
) -> None:
    """Aynı dosyayı kullanan bütün kayıtları silme işleminden önce değerlendir."""
    references = (Path(media_dir) / "references").resolve()
    anchors = (Path(media_dir) / "anchors").resolve()
    setup = Path(media_dir).resolve() / "setup"
    protected: set[Path] = set()
    candidates: dict[Path, list[Observation | Sighting]] = defaultdict(list)
    missing: list[Observation | Sighting] = []

    def collect(raw_path: str | None, row: Observation | Sighting | None = None) -> None:
        path = resolve_media_path(raw_path, media_dir)
        if path is None:
            if row is not None and _is_missing(raw_path, media_dir):
                missing.append(row)
            return
        if path.is_relative_to(references) or path.is_relative_to(anchors) or path.is_relative_to(setup):
            return
        if row is None:
            protected.add(path)
        else:
            candidates[path].append(row)

    for raw_path in session.scalars(select(ItemReference.image_path)):
        collect(raw_path)
    for raw_path in session.scalars(select(Anchor.image_path).where(Anchor.image_path.is_not(None))):
        collect(raw_path)

    active: set[int] = set()
    observations = (
        select(Observation)
        .options(load_only(Observation.image_path, Observation.status, Observation.created_at))
        .where(Observation.image_path.is_not(None) | Observation.status.in_(ACTIVE_STATUSES))
    )
    for obs in session.scalars(observations):
        if obs.status in ACTIVE_STATUSES:
            active.add(obs.id)
        expired = obs.status not in ACTIVE_STATUSES and _utc(obs.created_at) < cutoff
        collect(obs.image_path, obs if expired else None)

    # last_seen ile aynı sıra ve koşul (relation ve anchor_id birlikte dolu). Kanıtsız bir sesli not da son konum olabilir.
    sightings = (
        select(Sighting)
        .options(load_only(Sighting.item_id, Sighting.observation_id, Sighting.anchor_id,
                           Sighting.relation, Sighting.seen_at, Sighting.evidence_path))
        .order_by(Sighting.item_id, Sighting.seen_at.desc(), Sighting.id.desc())
    )
    located: set[int] = set()
    for sg in session.scalars(sightings):
        latest = sg.relation is not None and sg.anchor_id is not None and sg.item_id not in located
        if latest:
            located.add(sg.item_id)
        expired = not latest and sg.observation_id not in active and _utc(sg.seen_at) < cutoff
        collect(sg.evidence_path, sg if expired else None)

    for path, rows in candidates.items():
        # Kayıtlar taranırken bir üst dizin başka bir hedefe bağlanmış olabilir.
        if path in protected or resolve_media_path(str(path), media_dir) != path:
            continue
        size = _unlink(path, report, dry_run=dry_run)
        if size is None:
            continue
        report.files += 1
        report.total_bytes += size
        for row in rows:
            if isinstance(row, Observation):
                report.observations += 1
            else:
                report.sightings += 1
            if not dry_run:
                _clear_path(row)

    report.missing_paths += len(missing)
    if not dry_run:
        for row in missing:
            _clear_path(row)


def _unlink(path: Path, report: CleanupReport, *, dry_run: bool) -> int | None:
    """Dosyayı sil ve boyutunu döndür. Silinemezse hata say, None döndür."""
    try:
        size = path.stat().st_size
        if not dry_run:
            path.unlink(missing_ok=True)
    except OSError:
        log.warning("Medya dosyası temizlenemedi", exc_info=True)
        report.errors += 1
        return None
    return size


def _clean_orphans(
    session: Session, report: CleanupReport, *, media_dir: str | Path, cutoff: datetime, dry_run: bool,
) -> None:
    """Hiçbir kaydın göstermediği eski ses ve kanıt dosyalarını sil."""
    files = []
    for folder in ORPHAN_FOLDERS:
        try:
            directory = Path(media_dir).resolve(strict=True) / folder
            # Bağlantılar izlenmez: çözülen yolu kendisinden farklı olan dosya başka bir klasöre (ör. references) aittir.
            files += [path for path in sorted(directory.rglob("*")) if resolve_media_path(str(path), media_dir) == path]
        except OSError:
            log.warning("Medya klasörü taranamadı: %s", folder, exc_info=True)
            report.errors += 1
    # Taranmayan videonun hazır kareleri yalnızca bir kopyadır, tarama gerekirse videodan yeniden çıkarır.
    files += [path for path in sorted((Path(media_dir).resolve() / "observations").glob("*.frames"))
              if resolve_media_path(str(path), media_dir) == path]

    # Yolun tamamı yerine dosya adı karşılaştırılır: kayıtlar konteynerdeki /data/media yolunu taşır, komut başka bir
    # MEDIA_DIR ile çalışırsa bütün kanıtlar sahipsiz görünürdü. Adlar uuid içerdiği için çakışmaz.
    known = set()
    for column in (Observation.image_path, Sighting.evidence_path, ItemReference.image_path, Anchor.image_path):
        for raw_path in session.scalars(select(column).where(column.is_not(None))):
            known.add(re.split(r"[\\/]", raw_path)[-1].casefold())
            if path := resolve_media_path(raw_path, media_dir):
                known.add(path.name.casefold())

    for path in files:
        try:
            recent = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc) >= cutoff
        except OSError:  # taramadan sonra silinmiş
            continue
        if recent or path.name.casefold() in known:
            continue
        size = _unlink(path, report, dry_run=dry_run)
        if size is not None:
            report.orphan_files += 1
            report.orphan_bytes += size


def cleanup_media(
    session: Session, *, media_dir: str | Path, retention_days: int = 0, dry_run: bool = False,
    now: datetime | None = None, clean_orphans: bool = False, orphan_min_age_seconds: int = ORPHAN_MIN_AGE,
) -> CleanupReport:
    """`retention_days` > 0 ise süresi dolan medyayı ve kırık yolları, `clean_orphans` ise sahipsiz dosyaları temizle."""
    report = CleanupReport()
    current = _utc(now or datetime.now(timezone.utc))
    report.drafts, report.errors = cleanup_drafts(media_dir, now=current, dry_run=dry_run)
    if retention_days > 0:
        _clean_expired(
            session, report, media_dir=media_dir, cutoff=current - timedelta(days=retention_days), dry_run=dry_run,
        )
        if not dry_run:
            session.commit()
    if clean_orphans:
        _clean_orphans(
            session, report, media_dir=media_dir, cutoff=current - timedelta(seconds=orphan_min_age_seconds),
            dry_run=dry_run,
        )
    return report


cleanup_old_media = cleanup_media  # önceki ad


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=settings.media_retention_days,
                        help="Saklama süresi (gün). Varsayılan MEDIA_RETENTION_DAYS, 0 kapalıdır.")
    parser.add_argument("--orphans", action="store_true",
                        help="Hiçbir kayda bağlı olmayan, 1 saatten eski ses ve kanıt dosyalarını da temizle.")
    parser.add_argument("--dry-run", action="store_true", help="Dosyalara ve kayıtlara dokunmadan özet göster.")
    args = parser.parse_args(argv)
    if args.days <= 0 and not args.orphans:
        print("Kayıtlı medya temizliği kapalı. Yalnızca 24 saatten eski oda taslakları denetleniyor.")

    with SessionLocal() as session:
        report = cleanup_media(
            session, media_dir=settings.media_dir, retention_days=args.days, dry_run=args.dry_run,
            clean_orphans=args.orphans,
        )
    action = "silinebilir (önizleme)" if args.dry_run else "silindi"
    if report.drafts:
        print(f"24 saatten eski {report.drafts} oda taslağı {action}.")
    if args.days > 0:
        print(f"{args.days} günden eski {report.files} dosya ({report.total_bytes} bayt) {action}. "
              f"{report.observations} gözlem, {report.sightings} kanıt, {report.errors} hata.")
        cleared = "boşaltılabilir (önizleme)" if args.dry_run else "boşaltıldı"
        print(f"Dosyası diskte bulunmayan {report.missing_paths} kayıt yolu {cleared}.")
    if args.orphans:
        print(f"Kayıtlara bağlı olmayan {report.orphan_files} dosya ({report.orphan_bytes} bayt) {action}. "
              f"Toplam {report.errors} hata.")
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Saklama süresi dolan yerel medyayı konum geçmişini bozmadan temizle."""

import argparse
import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session, load_only

from .config import get_settings
from .db import SessionLocal
from .media import resolve_media_path
from .models import ItemReference, Observation, Sighting

log = logging.getLogger(__name__)


@dataclass
class CleanupReport:
    """Önizlemede adayları, gerçek çalışmada başarıyla temizlenenleri sayar."""

    files: int = 0
    total_bytes: int = 0
    observations: int = 0
    sightings: int = 0
    errors: int = 0


def _utc(value: datetime) -> datetime:
    # SQLite saat dilimi bilgisini saklamaz.
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def cleanup_old_media(
    session: Session, *, media_dir: str | Path, retention_days: int,
    dry_run: bool = False, now: datetime | None = None,
) -> CleanupReport:
    """Aynı dosyayı kullanan bütün kayıtları silme işleminden önce değerlendir."""
    report = CleanupReport()
    if retention_days <= 0:
        return report

    cutoff = _utc(now or datetime.now(timezone.utc)) - timedelta(days=retention_days)
    references = (Path(media_dir) / "references").resolve()
    protected: set[Path] = set()
    candidates: dict[Path, list[Observation | Sighting]] = defaultdict(list)

    def collect(raw_path: str | None, row: Observation | Sighting | None = None) -> None:
        path = resolve_media_path(raw_path, media_dir)
        if path is None or path.is_relative_to(references):
            return
        if row is None:
            protected.add(path)
        else:
            candidates[path].append(row)

    for raw_path in session.scalars(select(ItemReference.image_path)):
        collect(raw_path)

    queued: set[int] = set()
    observations = (
        select(Observation)
        .options(load_only(Observation.image_path, Observation.status, Observation.created_at))
        .where(Observation.image_path.is_not(None) | (Observation.status == "queued"))
    )
    for obs in session.scalars(observations):
        if obs.status == "queued":
            queued.add(obs.id)
        expired = obs.status != "queued" and _utc(obs.created_at) < cutoff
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
        expired = not latest and sg.observation_id not in queued and _utc(sg.seen_at) < cutoff
        collect(sg.evidence_path, sg if expired else None)

    for path, rows in candidates.items():
        # Kayıtlar taranırken bir üst dizin başka bir hedefe bağlanmış olabilir.
        if path in protected or resolve_media_path(str(path), media_dir) != path:
            continue
        try:
            size = path.stat().st_size
            if not dry_run:
                path.unlink(missing_ok=True)
        except OSError:
            log.warning("Medya dosyası temizlenemedi", exc_info=True)
            report.errors += 1
            continue

        report.files += 1
        report.total_bytes += size
        for row in rows:
            if isinstance(row, Observation):
                report.observations += 1
                if not dry_run:
                    row.image_path = None
            else:
                report.sightings += 1
                if not dry_run:
                    row.evidence_path = None

    if not dry_run:
        session.commit()
    return report


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--days", type=int, default=settings.media_retention_days,
                        help="Saklama süresi (gün). Varsayılan MEDIA_RETENTION_DAYS, 0 kapalıdır.")
    parser.add_argument("--dry-run", action="store_true", help="Dosyalara ve kayıtlara dokunmadan özet göster.")
    args = parser.parse_args(argv)
    if args.days <= 0:
        print("Medya temizliği kapalı. Etkinleştirmek için --days ile pozitif bir gün sayısı verin.")
        return 0

    with SessionLocal() as session:
        report = cleanup_old_media(
            session, media_dir=settings.media_dir, retention_days=args.days, dry_run=args.dry_run,
        )
    action = "silinebilir (önizleme)" if args.dry_run else "silindi"
    print(f"{args.days} günden eski {report.files} dosya ({report.total_bytes} bayt) {action}. "
          f"{report.observations} gözlem, {report.sightings} kanıt, {report.errors} hata.")
    return 1 if report.errors else 0


if __name__ == "__main__":
    raise SystemExit(main())

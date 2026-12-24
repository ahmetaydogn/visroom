"""Elle tekilleştirme yalnızca doğrulanmış dosyalara ve aynı eşyanın referanslarına dokunur."""

from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock

import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app import referans_tekille
from app.config import get_settings
from app.models import EMBED_DIM, Item, ItemReference, Observation, ObservationSource, utcnow


@pytest.fixture
def files(db_session, monkeypatch):
    db = db_session
    monkeypatch.setattr(referans_tekille, "SessionLocal", lambda: nullcontext(db))
    root = Path(get_settings().media_dir) / "references"
    root.mkdir(parents=True)
    db.add_all([Item(name=name, detector_prompt="mouse") for name in ("Fare", "Farem")])
    db.flush()
    paths = {}
    for i in range(1, 8):
        path = root / f"{i}.jpg"
        paths[i] = path
        if i < 6:
            path.write_bytes(b"ayni" if i < 4 else b"ikinci")
        db.add(ItemReference(id=i, item_id=1, image_path=str(path),
                             embedding=[.1] * EMBED_DIM if i in (2, 3) else None))
    db.add(ItemReference(id=8, item_id=2, image_path=str(paths[3])))
    db.commit()
    return paths


def test_dry_run_and_repeat_command(files, db_session, capsys):
    db = db_session
    referans_tekille.main(["--dry-run"])
    preview = capsys.readouterr().out
    assert "3 fazla referans silinecek" in preview
    assert "referans 1 silinecek, referans 2" in preview
    assert "referans 5 silinecek, referans 4" in preview
    assert db.query(ItemReference).count() == 8
    assert all(files[i].is_file() for i in range(1, 6))
    referans_tekille.main([])
    assert "3 fazla referans silindi" in capsys.readouterr().out
    assert list(db.scalars(select(ItemReference.id).order_by(ItemReference.id))) == [2, 4, 6, 7, 8]
    assert [i for i, path in files.items() if path.exists()] == [2, 3, 4]
    referans_tekille.main([])
    assert "0 fazla referans silindi" in capsys.readouterr().out


@pytest.mark.parametrize("args", [[], ["--dry-run"]])
def test_active_scan_blocks_command_but_stalled_does_not(files, db_session, args):
    obs = Observation(source=ObservationSource.video, status="processing")
    db_session.add(obs)
    db_session.commit()
    with pytest.raises(SystemExit, match="Tarama sürüyor"):
        referans_tekille.main(args)
    assert files[1].exists() and db_session.query(ItemReference).count() == 8
    obs.status_at = obs.created_at = utcnow() - timedelta(hours=7)
    db_session.commit()
    referans_tekille.main(args)
    assert files[1].exists() == bool(args)


def test_commit_failure_keeps_every_file_and_row(files, db_session, monkeypatch):
    monkeypatch.setattr(db_session, "commit", Mock(side_effect=IntegrityError("commit", {}, Exception())))
    with pytest.raises(SystemExit, match="bağlı kayıtlar"):
        referans_tekille.main([])
    assert db_session.query(ItemReference).count() == 8
    assert all(files[i].is_file() for i in range(1, 6))

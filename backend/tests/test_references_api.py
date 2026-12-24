"""Görev 2.1: eşyaya çoklu referans fotoğraf (API). Bellekte SQLite, Redis/GPU yok (iş kuyruğu sahte)."""

import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import OperationalError

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from app import main
from app.db import get_session
from app.models import EMBED_DIM, Item, ItemReference


@pytest.fixture
def api(db_session, tmp_path, monkeypatch):
    enqueue = mock.Mock()
    monkeypatch.setattr(main.jobs, "enqueue_reference", enqueue)
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(media_dir=str(tmp_path)))
    main.app.dependency_overrides[get_session] = lambda: db_session
    try:
        # Bağlam yöneticisi olmadan: lifespan (PostgreSQL'e init_db) çalışmaz.
        yield TestClient(main.app), db_session, enqueue, tmp_path
    finally:
        main.app.dependency_overrides.clear()


def _item(db, name="termos"):
    item = Item(name=name, detector_prompt="thermos", aliases=[])
    db.add(item)
    db.commit()
    return item.id


def _files(name="termos.jpg", content=b"\xff\xd8\xff fake jpeg"):
    return {"image": (name, content, "image/jpeg")}


def _photos(tmp_path):
    return list((tmp_path / "references").glob("*"))


def test_reference_full_flow(api):
    client, db, enqueue, tmp_path = api
    item_id = _item(db)
    url = f"/items/{item_id}/references"
    assert client.get(url).json() == []

    committed = []
    enqueue.side_effect = lambda _ref_id: committed.append(not db.in_transaction())
    first = client.post(url, files=_files())
    second = client.post(url, files=_files("yandan.png", b"ikinci aci"))
    assert first.status_code == second.status_code == 200
    first, second = first.json(), second.json()
    assert set(first) == {"id", "item_id", "image_url", "has_embedding"}
    assert first["image_url"] == f"{url}/{first['id']}/image"
    assert first["item_id"] == item_id and first["has_embedding"] is False
    first_path = Path(db.get(ItemReference, first["id"]).image_path)
    second_path = Path(db.get(ItemReference, second["id"]).image_path)
    assert first_path.is_file() and second_path.is_file()
    assert first["id"] != second["id"] and first_path.read_bytes() != second_path.read_bytes()
    assert enqueue.call_args_list == [mock.call(first["id"]), mock.call(second["id"])]
    assert committed == [True, True]  # kuyruğa atıldığı anda kayıt kalıcı

    assert client.get(url).json() == [first, second]  # id sırası

    db.get(ItemReference, first["id"]).embedding = [0.1] * EMBED_DIM  # worker'ın yaptığı
    db.commit()
    db.expire_all()  # gömme veritabanından geri okunsun
    assert [r["has_embedding"] for r in client.get(url).json()] == [True, False]

    r = client.delete(f"{url}/{first['id']}")
    assert r.status_code == 200 and r.json() == {"deleted": first["id"]}
    db.expire_all()
    assert db.get(ItemReference, first["id"]) is None
    assert not first_path.exists()
    assert client.get(url).json() == [second]
    assert _photos(tmp_path) == [second_path]


def test_references_listed_per_item(api):
    client, db, *_ = api
    a, b = _item(db, "termos"), _item(db, "cüzdan")
    client.post(f"/items/{a}/references", files=_files())
    assert len(client.get(f"/items/{a}/references").json()) == 1
    assert client.get(f"/items/{b}/references").json() == []


def test_duplicate_content_returns_existing_reference_under_item_lock(api, monkeypatch):
    client, db, enqueue, root = api
    first, second = _item(db), _item(db, "Matara")
    url = f"/items/{first}/references"
    saved = client.post(url, files=_files()).json()
    db.get(ItemReference, saved["id"]).embedding = [.2] * EMBED_DIM
    db.commit()
    scalar = mock.Mock(wraps=db.scalar)
    monkeypatch.setattr(db, "scalar", scalar)
    response = client.post(url, files=_files("ayni.heic"))
    # SQLite kilit sözcüğünü yok sayar, ifadenin PostgreSQL karşılığına bak.
    assert str(scalar.call_args_list[0].args[0].compile(dialect=postgresql.dialect())).endswith("FOR UPDATE")
    assert response.status_code == 200 and response.json() == {**saved, "has_embedding": True}
    assert len(_photos(root)) == db.query(ItemReference).count() == 1
    enqueue.assert_called_once_with(saved["id"])
    other = client.post(f"/items/{second}/references", files=_files()).json()
    assert other["item_id"] == second and other["id"] != saved["id"]
    assert enqueue.call_count == len(_photos(root)) == 2


def test_unavailable_files_are_not_duplicates(api, monkeypatch):
    client, db, enqueue, root = api
    item_id = _item(db)
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(media_dir=str(root / "media")))
    outside = root / "disarida.jpg"
    outside.write_bytes(_files()["image"][1])
    for path in [outside, root / "media" / "yok.jpg"]:
        db.add(ItemReference(item_id=item_id, image_path=str(path)))
    db.commit()
    response = client.post(f"/items/{item_id}/references", files=_files())
    assert response.status_code == 200 and db.query(ItemReference).count() == 3
    enqueue.assert_called_once_with(response.json()["id"])


def test_unknown_item_404(api):
    client, db, enqueue, tmp_path = api
    ref_id = client.post(f"/items/{_item(db)}/references", files=_files()).json()["id"]
    enqueue.reset_mock()
    assert client.get("/items/999/references").status_code == 404
    assert client.post("/items/999/references", files=_files()).status_code == 404
    assert client.delete(f"/items/999/references/{ref_id}").status_code == 404
    enqueue.assert_not_called()
    assert db.query(ItemReference).count() == 1 and len(_photos(tmp_path)) == 1


def test_delete_unknown_reference_404(api):
    client, db, *_ = api
    assert client.delete(f"/items/{_item(db)}/references/999").status_code == 404


def test_delete_other_items_reference_404_keeps_it(api):
    client, db, *_ = api
    owner, other = _item(db, "termos"), _item(db, "cüzdan")
    ref = client.post(f"/items/{owner}/references", files=_files()).json()
    assert client.delete(f"/items/{other}/references/{ref['id']}").status_code == 404
    assert db.query(ItemReference).count() == 1
    assert Path(db.get(ItemReference, ref["id"]).image_path).is_file()


def test_delete_when_file_already_missing(api):
    client, db, *_ = api
    url = f"/items/{_item(db)}/references"
    ref = client.post(url, files=_files()).json()
    Path(db.get(ItemReference, ref["id"]).image_path).unlink()
    assert client.delete(f"{url}/{ref['id']}").status_code == 200
    assert db.query(ItemReference).count() == 0


def test_bad_suffix_400(api):
    client, db, enqueue, tmp_path = api
    r = client.post(f"/items/{_item(db)}/references", files=_files("virus.exe"))
    assert r.status_code == 400
    assert db.query(ItemReference).count() == 0 and _photos(tmp_path) == []
    enqueue.assert_not_called()


def _break_commit(db, monkeypatch):
    monkeypatch.setattr(db, "commit", mock.Mock(side_effect=OperationalError("commit", {}, Exception("db yok"))))


def test_add_commit_failure_removes_photo_and_no_enqueue(api, monkeypatch):
    client, db, enqueue, tmp_path = api
    item_id = _item(db)
    save = mock.Mock(side_effect=main._save_upload)
    monkeypatch.setattr(main, "_save_upload", save)
    _break_commit(db, monkeypatch)
    with pytest.raises(OperationalError):
        client.post(f"/items/{item_id}/references", files=_files())
    save.assert_called_once()  # dosya gerçekten yazılmıştı
    assert _photos(tmp_path) == []
    assert db.query(ItemReference).count() == 0
    enqueue.assert_not_called()


def test_delete_commit_failure_keeps_photo(api, monkeypatch):
    client, db, *_ = api
    url = f"/items/{_item(db)}/references"
    ref = client.post(url, files=_files()).json()
    _break_commit(db, monkeypatch)
    with pytest.raises(OperationalError):
        client.delete(f"{url}/{ref['id']}")
    assert Path(db.get(ItemReference, ref["id"]).image_path).is_file()

"""Görev 1.1: yerel Ollama doğrulaması ve yükleme koruması (GPU ve veritabanı gerekmez)."""

import io
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from fastapi import HTTPException, UploadFile
from pydantic import ValidationError
from sqlalchemy import text

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from app import main
from app.config import Settings
from app.db import SessionLocal, get_session
from app.models import Room


# --- ollama_url doğrulayıcısı ---
@pytest.mark.parametrize(
    "url",
    ["http://localhost:11434", "http://127.0.0.1:11434", "http://[::1]:11434", "http://ollama:11434",
     "http://LOCALHOST:11434"],
)
def test_ollama_url_local_accepted(url):
    assert Settings(_env_file=None, ollama_url=url).ollama_url == url


@pytest.mark.parametrize(
    "url",
    ["https://api.example.com", "http://192.168.1.20:11434", "http://ollama.example.com:11434",
     "http://localhost.evil.com", "not a url"],
)
def test_ollama_url_remote_rejected(url):
    with pytest.raises(ValidationError, match="OLLAMA_URL yerel olmalı"):
        Settings(_env_file=None, ollama_url=url)


# --- _save_upload ---
@pytest.fixture
def media(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "get_settings", lambda: SimpleNamespace(media_dir=str(tmp_path)))
    return tmp_path


def _upload(name: str, data: bytes) -> UploadFile:
    return UploadFile(file=io.BytesIO(data), filename=name)


@pytest.mark.parametrize("name", ["oda.jpg", "oda.JPEG", "oda.png", "oda.webp", "oda.heic", "oda.HEIF"])
def test_save_upload_allowed(media, name):
    path = Path(main._save_upload(_upload(name, b"veri"), "observations"))
    assert path.parent == media / "observations"
    assert path.suffix == Path(name).suffix.lower()
    assert path.read_bytes() == b"veri"


@pytest.mark.parametrize("name", ["IMG_0001.heic", "IMG_0001.HEIF"])
def test_upload_heic_returns_200(media, db_session, monkeypatch, name):
    """Uçtan uca HTTP: telefon fotoğrafı 200 döner, küçük harf uzantıyla saklanır ve kuyruğa girer."""
    enqueue = mock.Mock()
    monkeypatch.setattr(main.jobs, "enqueue_observation", enqueue)
    room = Room(name="oda")
    db_session.add(room)
    db_session.commit()
    monkeypatch.setitem(main.app.dependency_overrides, get_session, lambda: db_session)
    # Bağlam yöneticisi olmadan: lifespan (PostgreSQL'e init_db) çalışmaz.
    r = TestClient(main.app).post("/observations", data={"room_id": room.id}, files={"image": (name, b"veri")})
    assert r.status_code == 200, r.text
    enqueue.assert_called_once_with(r.json()["id"])
    assert [p.suffix for p in (media / "observations").iterdir()] == [Path(name).suffix.lower()]


@pytest.mark.parametrize("name", ["virus.exe", "oda.jpg.exe", "uzantisiz", "sayfa.html"])
def test_save_upload_bad_suffix_400(media, name):
    with pytest.raises(HTTPException) as e:
        main._save_upload(_upload(name, b"MZ"), "observations")
    assert e.value.status_code == 400
    assert not (media / "observations").exists() or not any((media / "observations").iterdir())


def test_save_upload_too_large_413_and_partial_removed(media):
    data = b"\0" * (main.MAX_UPLOAD_BYTES + 1)
    with pytest.raises(HTTPException) as e:
        main._save_upload(_upload("buyuk.jpg", data), "observations")
    assert e.value.status_code == 413
    assert not any((media / "observations").iterdir())


def test_save_upload_exactly_limit_ok(media):
    path = main._save_upload(_upload("tam.png", b"\0" * main.MAX_UPLOAD_BYTES), "references")
    assert (media / "references").exists()
    assert sum(p.stat().st_size for p in (media / "references").iterdir()) == main.MAX_UPLOAD_BYTES
    assert path.endswith(".png")


@pytest.mark.parametrize("url", ["ftp://localhost:11434", "file://localhost/etc/passwd", "ws://ollama:11434"])
def test_ollama_url_non_http_scheme_rejected(url):
    """D3: yerel host olsa da şema http/https olmalı."""
    with pytest.raises(ValidationError, match="http veya https"):
        Settings(_env_file=None, ollama_url=url)


def test_ollama_url_https_local_accepted():
    assert Settings(_env_file=None, ollama_url="https://localhost:11434").ollama_url == "https://localhost:11434"


def test_forgotten_session_mock_cannot_reach_real_database():
    """conftest.py engeli: varsayılan adres geliştiricinin canlı kayıtlarıdır."""
    with SessionLocal() as session, pytest.raises(AssertionError, match="gerçek veritabanı"):
        session.execute(text("select 1"))

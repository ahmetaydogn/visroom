import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest import mock  # noqa: E402

import pytest  # noqa: E402


@pytest.fixture
def web():
    assets = Path(__file__).resolve().parents[2] / "web" / "assets"
    return lambda module: (assets / f"{module}.js").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch, tmp_path):
    """Testleri yerel .env dosyasından, dış ortamın bağlantı adreslerinden ve önceki testlerin ayarlarından yalıt.
    Test dosyaları bu adla başka bir fixture tanımlamamalı: aynı ad buradaki yalıtımı devre dışı bırakır."""
    from app.config import Settings, get_settings

    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)
    for name in (
        "ITEM_VLM_MODEL", "ITEM_VLM_BASE_URL", "OPENROUTER_API_KEY",
        "SETUP_CHECK_ENABLED", "SETUP_NOTE_ENABLED", "TWIN_ANCHORS_ENABLED", "SURFACE_CHECK_ENABLED",
    ):
        monkeypatch.delenv(name, raising=False)
    # Sahte dedektörlü tarama testleri bu adımı beklemez. Kendi testleri ayarı açar.
    monkeypatch.setenv("PHOTO_SEARCH_ENABLED", "false")
    monkeypatch.setenv("BOOK_OCR_ENABLED", "false")
    get_settings.cache_clear()
    monkeypatch.setattr("app.main._media_cache", None)
    try:
        yield
    finally:
        get_settings.cache_clear()


@pytest.fixture(autouse=True)
def block_real_http(monkeypatch):
    """Taklidi unutulan bir istek geliştiricinin çalışan Ollama'sına veya buluta gitmesin, test açıkça düşsün."""
    import httpx

    def blocked(self, request):
        raise AssertionError(f"Testte gerçek HTTP isteği: {request.method} {request.url}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", blocked)


@pytest.fixture(autouse=True)
def block_real_database(monkeypatch):
    """`SessionLocal` taklidi unutulan bir test varsayılan adresteki canlı PostgreSQL'e bağlanmasın, açıkça düşsün.
    Testler bellekteki SQLite veritabanını (`db_session`) kullanır."""
    import psycopg

    def blocked(*args, **kwargs):
        raise AssertionError("Testte gerçek veritabanı bağlantısı: db_session kullan veya SessionLocal'i taklit et")

    monkeypatch.setattr(psycopg, "connect", blocked)


@pytest.fixture
def ollama_post(monkeypatch):
    """Yerel Ollama istemcisinin `post` metodunu taklit et. Her istemci ortamdaki proxy ayarlarını yok saymalı
    (trust_env=False) ve kapatılmalıdır. İstemcinin zaman aşımı çağrının `timeout` değeri olarak görünür."""
    import httpx

    post, open_clients = mock.Mock(), []

    class Client:
        def __init__(self, *, trust_env, timeout=None):
            assert trust_env is False
            self.timeout = timeout

        def __enter__(self):
            open_clients.append(self)
            return self

        def __exit__(self, *exc):
            open_clients.remove(self)

        def post(self, url, **kwargs):
            assert self in open_clients
            return post(url, **{"timeout": self.timeout, **kwargs})

    monkeypatch.setattr(httpx, "Client", Client)
    yield post
    assert open_clients == []


@pytest.fixture
def db_session():
    """Bellekte SQLite: veritabanı sorgularını PostgreSQL'siz test etmek için (pgvector sütunları boş kalır).
    Yabancı anahtarlar PostgreSQL'deki gibi denetlenir. SQLite bunu varsayılan olarak yapmaz."""
    from sqlalchemy import create_engine, event
    from sqlalchemy.orm import sessionmaker
    from sqlalchemy.pool import StaticPool

    from app import models  # noqa: F401  (tabloları kaydeder)
    from app.db import Base

    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})

    @event.listens_for(engine, "connect")
    def enable_foreign_keys(connection, _record):
        connection.execute("PRAGMA foreign_keys=ON")

    Base.metadata.create_all(engine)
    session = sessionmaker(bind=engine, expire_on_commit=False)()
    try:
        yield session
    finally:
        session.close()
        engine.dispose()

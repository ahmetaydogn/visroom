import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def isolate_settings(monkeypatch, tmp_path):
    """Testleri yerel .env dosyasından, dış ortamın bağlantı adreslerinden ve önceki testlerin ayarlarından yalıt.
    Test dosyaları bu adla başka bir fixture tanımlamamalı: aynı ad buradaki yalıtımı devre dışı bırakır."""
    from app.config import Settings, get_settings

    monkeypatch.setitem(Settings.model_config, "env_file", None)
    monkeypatch.setenv("MEDIA_DIR", str(tmp_path / "media"))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)
    get_settings.cache_clear()
    try:
        yield
    finally:
        get_settings.cache_clear()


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

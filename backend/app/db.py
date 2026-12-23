from collections.abc import Iterator
from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import get_settings


# Aynı anda açılan API süreçleri göçleri sırayla uygulasın. "visroom" harflerinden oluşan sabit 64 bitlik anahtar.
MIGRATION_LOCK_KEY = 0x766973726F6F6D


class Base(DeclarativeBase):
    pass


engine = create_engine(get_settings().database_url, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)


def alembic_config(database_url: str | None = None) -> Config:
    """Uygulamanın günlük ayarlarını koruyan Alembic yapılandırmasını hazırlar."""
    cfg = Config(str(Path(__file__).resolve().parent.parent / "alembic.ini"))
    cfg.attributes["configure_logger"] = False
    if database_url is not None:
        # ConfigParser, URL'deki yüzde işaretlerini biçimlendirme kodu sayar.
        cfg.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return cfg


def init_db(bind: Engine | None = None) -> None:
    """Eski create_all şemasını yerinde damgalar ve bekleyen göçleri uygular. Hepsi tek işlemdedir: env.py açık
    işlemi görünce kendi commit'ini yapmaz, PostgreSQL danışma kilidi son göç de bitene kadar tutulur."""
    target_engine = bind or engine
    cfg = alembic_config()
    with target_engine.begin() as connection:
        cfg.attributes["connection"] = connection
        if connection.dialect.name == "postgresql":
            # Kilit ilk ifadedir: bekleyen süreç aşağıdaki tablo listesini öteki süreç bitince, güncel haliyle okur.
            connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATION_LOCK_KEY})
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

        tables = inspect(connection).get_table_names()
        if "alembic_version" not in tables and "rooms" in tables:
            command.stamp(cfg, "0001_initial")
        command.upgrade(cfg, "head")


def get_session() -> Iterator[Session]:
    with SessionLocal() as session:
        yield session

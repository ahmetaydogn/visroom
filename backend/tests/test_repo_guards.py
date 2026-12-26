"""Depo korumaları: ajan belgeleri, .env.example, docker-compose, Dockerfile ve göçler birbirinden kopmasın.
GPU, ağ ve Docker gerektirmez."""

import re
from itertools import takewhile
from pathlib import Path

import pytest
import yaml
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import create_engine

from app import models  # noqa: F401  (tabloları Base.metadata'ya kaydeder)
from app.config import Settings
from app.db import Base, alembic_config, init_db

REPO = Path(__file__).resolve().parents[2]
# "KEY=değer" veya "# KEY=değer". Değer boşluksuzdur ya da JSON listesidir: "# LLM_PROVIDER=... seçilirse" gibi
# açıklama cümleleri ayar satırı sayılmaz.
ENV_LINE = re.compile(r"(?:#\s*)?([A-Z][A-Z0-9_]*)=(?:\[.*\]|\S*)\s*")


@pytest.fixture
def eng():
    engine = create_engine("sqlite://")
    try:
        yield engine
    finally:
        engine.dispose()


def _environment(service: dict) -> dict[str, str]:
    """Compose ortam değişkenleri sözlük veya "KEY=değer" listesi olabilir."""
    env = service.get("environment") or {}
    if isinstance(env, list):
        env = dict(entry.partition("=")[::2] for entry in env)
    return {key: str(value) for key, value in env.items()}


def test_agents_and_claude_parity():
    """İki ajan belgesi, aracın adını taşıyan ilk satır dışında bayt bayt aynı olmalı."""
    agents, claude = ((REPO / name).read_bytes() for name in ("AGENTS.md", "CLAUDE.md"))
    (agents_title, *agents_body), (claude_title, *claude_body) = (
        data.splitlines(keepends=True) for data in (agents, claude)
    )
    assert agents_title.startswith(b"# Visroom: ") and claude_title.startswith(b"# Visroom: ")
    assert agents_body and agents_body == claude_body
    # Git satır sonunu işletim sistemine göre çevirebilir (LF veya CRLF). Karışık satır sonu ise bozuk kayıttır.
    assert len(set(re.findall(rb"\r\n|\r|\n", agents))) == 1
    assert len(set(re.findall(rb"\r\n|\r|\n", claude))) == 1


@pytest.mark.parametrize("name", ["AGENTS.md", "CLAUDE.md"])
def test_agent_docs_fit_reading_limit(name):
    """Codex 32 KB'tan sonrasını okumaz: belge 50 KB iken dokunulmamış set kuralları ona hiç ulaşmamıştı."""
    assert len((REPO / name).read_bytes()) <= 28_000, "ayrıntıyı docs/ altına taşı"


def test_agent_docs_map_is_current():
    """Okuma tablosu bütün konu belgelerini göstermeli, adı geçen dosyalar yerinde olmalı."""
    text = (REPO / "AGENTS.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (.+) \| `docs/(\w+\.md)` \|$", text, re.MULTILINE)
    assert {doc for _, doc in rows} == {path.name for path in (REPO / "docs").glob("*.md")}

    files = [name for cell, _ in rows for name in re.findall(r"`([^`]+)`", cell)]
    assert files
    bases = (REPO / "backend" / "app", REPO / "backend", REPO)
    assert [name for name in files if not any(list(base.glob(name)) for base in bases)] == []


def test_devir_has_archive_warning():
    """Eski devir notu güncel kural sanılmasın."""
    head = (REPO / "DEVIR.md").read_text(encoding="utf-8").splitlines()[:15]
    assert "> [!WARNING]" in head
    warning = "\n".join(takewhile(lambda line: line.startswith(">"), head[head.index("> [!WARNING]"):]))
    for expected in ("ARŞİV", "TARİHSEL", "AGENTS.md"):
        assert expected in warning


def test_env_example_covers_all_settings():
    text = (REPO / ".env.example").read_text(encoding="utf-8")
    documented = {match[1] for line in text.splitlines() if (match := ENV_LINE.fullmatch(line))}
    missing = {name.upper() for name in Settings.model_fields} - documented
    assert missing == set()

    for name in ("CLOUD_API_KEY", "OPENROUTER_API_KEY"):
        keys = re.findall(rf"{name}[ \t]*=[ \t]*(\S*)", text)
        # Yalnızca sayılar karşılaştırılır: yanlışlıkla yazılmış bir anahtar test çıktısına düşmesin.
        found, filled = len(keys), sum(map(bool, keys))
        assert found >= 1
        assert filled == 0


def test_github_actions_runs_offline_suite_with_read_only_permissions():
    source = (REPO / ".github/workflows/test.yml").read_text(encoding="utf-8")
    workflow = yaml.safe_load(source)
    assert workflow["on"] == {event: {"branches": ["main"]} for event in ("push", "pull_request")}
    assert workflow["permissions"] == {"contents": "read"} and "secrets" not in source.lower()
    assert workflow["concurrency"]["cancel-in-progress"] is True
    assert "github.ref" in workflow["concurrency"]["group"]
    job = workflow["jobs"]["test"]
    assert job["runs-on"] == "ubuntu-latest" and job["timeout-minutes"] == 15
    assert job["defaults"]["run"]["working-directory"] == "backend"
    steps = job["steps"]
    actions = {s["uses"].split("@")[0]: s.get("with", {}) for s in steps if "uses" in s}
    assert actions["actions/setup-python"]["python-version"] == "3.12"
    assert actions["actions/setup-node"]["node-version"] == "22"
    assert [s["run"] for s in steps if "run" in s] == [
        'pip install -e ".[dev]"', "python -m pytest -q -W error -p no:cacheprovider",
    ]


def test_docker_compose_security_and_vram_guards():
    services = yaml.safe_load((REPO / "docker-compose.yml").read_text(encoding="utf-8"))["services"]

    # Şifresiz veritabanı, API ve Ollama yerel ağa açılmasın.
    published = [(name, str(port)) for name, service in services.items() for port in service.get("ports", [])]
    assert published
    assert [entry for entry in published if not entry[1].startswith("127.0.0.1:")] == []

    # Redis host'a hiç açılmaz ve kuyruktaki işleri diske yazar.
    redis = services["redis"]
    assert "ports" not in redis
    command = redis["command"]
    assert "--appendonly yes" in (command if isinstance(command, str) else " ".join(command))

    # Metin ve görsel model birlikte 8 GB VRAM'e sığmaz.
    assert _environment(services["ollama"])["OLLAMA_MAX_LOADED_MODELS"] == "1"
    # 8B görsel model bellek payını bu ayarlarla küçültür, q8_0 yalnızca flash attention ile etkindir.
    assert {k: v for k, v in _environment(services["ollama"]).items() if k in (
        "OLLAMA_NUM_PARALLEL", "OLLAMA_FLASH_ATTENTION", "OLLAMA_KV_CACHE_TYPE",
    )} == {"OLLAMA_NUM_PARALLEL": "1", "OLLAMA_FLASH_ATTENTION": "1", "OLLAMA_KV_CACHE_TYPE": "q8_0"}
    # Yeni kabın ilk sorusu CUDA derlemesini beklemesin.
    assert "ollama_cuda:/root/.nv" in services["ollama"]["volumes"]

    for name in ("api", "worker"):
        service = services[name]
        assert service["restart"] == "unless-stopped"
        # ./data dışındaki bütün yerel bağlar koddur ve salt okunur olmalıdır.
        code = [bind for bind in map(str, service["volumes"]) if bind.startswith(".") and not bind.startswith("./data")]
        assert any(bind.startswith("./backend/app:") for bind in code)
        assert [bind for bind in code if not bind.endswith(":ro")] == []


def test_dockerfile_no_syntax_directive():
    """`# syntax=` satırı frontend imajını çekerken derlemeyi askıda bırakıyordu."""
    text = (REPO / "backend" / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^\s*#\s*syntax\s*=", text, re.IGNORECASE | re.MULTILINE) is None


def test_alembic_matches_models_metadata(eng):
    """Modele eklenen her tablo, sütun ve indeksin göçü de yazılmış olmalı."""
    init_db(eng)
    with eng.connect() as connection:
        # SQLite vektör sütununu kendi türüyle geri okuyamaz, türler karşılaştırılmaz.
        context = MigrationContext.configure(connection, opts={"compare_type": False})
        assert context.get_current_revision() == ScriptDirectory.from_config(alembic_config()).get_current_head()
        assert compare_metadata(context, Base.metadata) == []

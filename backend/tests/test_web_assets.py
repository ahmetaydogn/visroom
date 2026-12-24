"""Derlemesiz arayüzün dosya sunumu ve güvenlik sınırları."""

import mimetypes
import re
import shutil
import subprocess
import warnings
from pathlib import Path

import pytest

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Using `httpx` with `starlette.testclient`")
    from fastapi.testclient import TestClient

from app.db import get_session
from app.main import WEB_DIR, app

ASSETS = WEB_DIR / "assets"


@pytest.fixture
def client():
    # Bağlam yöneticisi kullanma. Sunucunun veritabanı açılışı bu teste ait değil.
    return TestClient(app)


@pytest.mark.parametrize("method,path,headers,status", [
    ("GET", "/", {}, 200),
    ("GET", "/assets/app.js", {}, 200),
    ("GET", "/assets/yok.js", {}, 404),
    ("GET", "/", {"Host": "yabanci.example"}, 400),
    ("POST", "/observations/1/retry", {"Origin": "https://yabanci.example"}, 403),
    ("GET", "/yok", {}, 404),
])
def test_same_origin_on_all_responses(client, method, path, headers, status):
    response = client.request(method, path, headers=headers)
    assert response.status_code == status
    assert response.headers["Cross-Origin-Resource-Policy"] == "same-origin"


def test_same_origin_on_server_error(monkeypatch):
    def unavailable():
        raise RuntimeError("bağlantı yok")

    monkeypatch.setitem(app.dependency_overrides, get_session, unavailable)
    response = TestClient(app, raise_server_exceptions=False).get("/rooms")
    assert response.status_code == 500
    assert response.headers["Cross-Origin-Resource-Policy"] == "same-origin"


def test_csp_only_for_shell(client):
    root = client.get("/")
    assert root.status_code == 200
    assert root.headers["cache-control"] == "no-cache"
    csp = {s.strip() for s in root.headers["content-security-policy"].split(";")}
    assert {"default-src 'self'", "script-src 'self'", "style-src 'self'", "img-src 'self' blob:",
            "frame-ancestors 'none'", "object-src 'none'", "base-uri 'none'"} <= csp
    assert '<script type="module" src="/assets/app.js"></script>' in root.text
    assert 'href="/assets/app.css"' in root.text
    assert not re.search(r"<style\b|\s(?:style|on\w+)=|(?:href|src)=\"(?:https?:)?//", root.text, re.I)
    docs = client.get("/docs")
    assert docs.status_code == 200 and "content-security-policy" not in docs.headers


@pytest.mark.parametrize("filename,mime", [("app.js", "text/javascript"), ("app.css", "text/css")])
def test_static_files_ignore_registry_and_revalidate(client, monkeypatch, filename, mime):
    for name in ("guess_type", "guess_file_type"):
        monkeypatch.setattr(mimetypes, name, lambda *a, **kw: ("text/plain", None), raising=False)
    path = "/assets/" + filename
    response = client.get(path)
    assert response.status_code == 200 and response.content == (ASSETS / filename).read_bytes()
    assert response.headers["content-type"].split(";")[0] == mime
    assert response.headers["cache-control"] == "no-cache"
    cached = client.get(path, headers={"If-None-Match": response.headers["etag"]})
    assert cached.status_code == 304 and cached.headers["cache-control"] == "no-cache"
    assert cached.content == b""


@pytest.mark.parametrize("path", ["%2e%2e/index.html", "..%2findex.html", "%2e%2e%5cindex.html", "missing.js"])
def test_assets_cannot_escape_directory(client, path):
    assert client.get("/assets/" + path).status_code == 404


def test_all_assets_are_local_and_safe(client):
    forbidden = re.compile(r"innerHTML|outerHTML|insertAdjacentHTML|document\s*\.\s*write|"
                           r"\beval\s*\(|\bconfirm\s*\(|new\s+Function\s*\(|\bstyle\s*=")
    for path in [WEB_DIR / "index.html", *ASSETS.rglob("*")]:
        if not path.is_file():
            continue
        source = path.read_text(encoding="utf-8")
        assert not forbidden.search(source), path
        assert not re.search(r"https?://", source.replace("http://www.w3.org/2000/svg", "")), path
        if path.parent == ASSETS:
            assert client.get("/assets/" + path.name).status_code == 200
            for module in re.findall(r'from "([^"]+)"', source):
                assert module.startswith("./") and (ASSETS / module).is_file(), module


def test_web_modules_with_node():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node kurulu değil")
    result = subprocess.run([node, "--test", str(Path(__file__).with_name("web.test.mjs"))],
                            cwd=WEB_DIR.parent, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr

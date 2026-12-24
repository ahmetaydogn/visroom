"""Görev 4.4 için ağ ve GPU kullanmayan sağlayıcı testleri."""

import base64
import io
from contextlib import nullcontext
from unittest.mock import Mock

import httpx
import pytest
from PIL import Image

from app import cloud_ai, llm
from app.config import Settings
from app.models import Item
from app.spatial import Box
from app.worker import vlm

KEY = "test-only-secret"
MODEL = "deepseek/deepseek-v4.1-flash-1214"
BASE = "https://openrouter.ai/api/v1"


# conftest.py'deki isolate_settings ile aynı adı taşımamalı, yoksa .env yalıtımı bu dosyada çalışmaz.
@pytest.fixture(autouse=True)
def clear_cloud_env(monkeypatch):
    for name in Settings.model_fields:
        if name.startswith("cloud_") or name in {"llm_provider", "vlm_provider", "ollama_url"}:
            monkeypatch.delenv(name.upper(), raising=False)


@pytest.fixture
def post(monkeypatch):
    request = Mock()
    monkeypatch.setattr(httpx, "post", request)
    return request


def completion(content):
    return httpx.Response(
        200, json={"choices": [{"message": {"content": content}}]},
        request=httpx.Request("POST", f"{BASE}/chat/completions"),
    )


def test_defaults_are_local():
    s = Settings(_env_file=None)
    assert s.llm_provider == s.vlm_provider == "ollama"
    assert s.cloud_api_key == s.cloud_http_referer == ""
    assert s.cloud_api_base_url == BASE
    assert s.item_vlm_base_url == BASE and not s.item_vlm_enabled
    assert s.item_vlm_model == s.openrouter_api_key == ""
    assert s.cloud_llm_model == s.cloud_vlm_model == MODEL
    assert s.cloud_reasoning_effort == "none"
    assert s.cloud_app_title == "Visroom"


def test_env_file_is_isolated(monkeypatch, tmp_path):
    (tmp_path / ".env").write_text("CLOUD_LLM_MODEL=disaridan\nWHISPER_MODEL=disaridan\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    s = Settings()  # _env_file verilmeden de çalışma klasöründeki .env okunmamalı
    assert s.cloud_llm_model == MODEL and s.whisper_model == "medium"


def test_invalid_cloud_reasoning_effort():
    with pytest.raises(ValueError, match="cloud_reasoning_effort"):
        Settings(_env_file=None, cloud_reasoning_effort="invalid")


def test_cloud_does_not_relax_ollama_url():
    with pytest.raises(ValueError, match="OLLAMA_URL yerel olmalı"):
        Settings(_env_file=None, ollama_url=BASE, llm_provider="openai_compat", cloud_api_key=KEY)


@pytest.mark.parametrize("url", [BASE, "http://127.0.0.1:8080/v1", "http://LOCALHOST", "http://[::1]:8080"])
def test_cloud_url_accepted(url):
    assert Settings(_env_file=None, cloud_api_base_url=url).cloud_api_base_url == url
    assert Settings(_env_file=None, item_vlm_base_url=url).item_vlm_base_url == url


@pytest.mark.parametrize("url", [
    "http://openrouter.ai/api/v1", "http://ollama", "http://192.168.1.2", "http://127.0.0.2",
    "http://localhost.example.org", "http://localhost@remote.example.org", "http://[::2]", "http://127.1",
    "ftp://localhost", "https:///api", "bozuk", "https://a b", "https://a:abc", "https://a:65536",
    "https://[bad", "https://[::1]9000", "https://%", "https://..", "https://a\\b", "https://a:0",
    "https://user:pass@example.org", "https://example.org/?key=123", "https://example.org/#test",
])
def test_cloud_url_rejected(url):
    with pytest.raises(ValueError, match="CLOUD_API_BASE_URL"):
        Settings(_env_file=None, cloud_api_base_url=url)
    with pytest.raises(ValueError, match="ITEM_VLM_BASE_URL"):
        Settings(_env_file=None, item_vlm_base_url=url)


@pytest.mark.parametrize("kind", ["llm", "vlm"])
def test_cloud_requires_key_and_only_its_own_model(kind, monkeypatch):
    monkeypatch.setenv(f"{kind.upper()}_PROVIDER", "openai_compat")
    with pytest.raises(ValueError, match="CLOUD_API_KEY"):
        Settings(_env_file=None, cloud_api_key=" \t ")
    monkeypatch.setenv("CLOUD_API_KEY", KEY)
    monkeypatch.setenv("CLOUD_LLM_MODEL", " ")
    monkeypatch.setenv("CLOUD_VLM_MODEL", " ")
    model_field = f"CLOUD_{kind.upper()}_MODEL"
    with pytest.raises(ValueError, match=model_field) as error:
        Settings(_env_file=None)
    assert KEY not in str(error.value)
    monkeypatch.setenv(model_field, MODEL)
    s = Settings(_env_file=None)
    assert s.cloud_api_key == KEY
    assert KEY not in repr(s) and KEY not in str(s)


@pytest.mark.parametrize(("content", "expected"), [
    (" düz metin ", " düz metin "), ("", ""), (None, None), ([], None), ({"text": "x"}, None),
    ([{"type": "text", "text": 42}, {"type": "image_url"}, None], None),
    ([
        {"type": "text", "text": "Mer"},
        {"type": "reasoning", "text": "gizli"},
        {"type": "text", "text": "haba!"},
    ], "Merhaba!"),
])
def test_extract_text_content(content, expected):
    assert cloud_ai.extract_text_content(content) == expected


def test_chat_completion_headers_and_payload(post):
    s = Settings(
        _env_file=None, cloud_api_base_url=f"{BASE}/", cloud_api_key=f" {KEY} ",
        cloud_http_referer=" https://example.org ", cloud_app_title=" Visroom ",
    )
    messages = [{"role": "user", "content": "Nerede?"}]
    post.return_value = completion([{"type": "text", "text": "Masada."}])
    result = cloud_ai.chat_completion(messages, model="text", max_tokens=128, temperature=0, timeout=30, settings=s)
    assert result == "Masada."
    post.assert_called_once_with(
        f"{BASE}/chat/completions",
        headers={
            "Authorization": f"Bearer {KEY}", "Content-Type": "application/json",
            "HTTP-Referer": "https://example.org", "X-Title": "Visroom",
        },
        json={
            "model": "text", "messages": messages, "stream": False, "reasoning_effort": "none",
            "max_tokens": 128, "temperature": 0,
        },
        timeout=30,
    )


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
def test_chat_completion_forwards_reasoning_effort(post, effort):
    s = Settings(_env_file=None, cloud_api_key=KEY, cloud_reasoning_effort=effort)
    post.return_value = completion("evet")
    cloud_ai.chat_completion([], model=MODEL, settings=s)
    assert post.call_args.kwargs["json"]["reasoning_effort"] == effort


def test_chat_completion_omits_unset_options(post, monkeypatch):
    s = Settings(
        _env_file=None, cloud_api_key=KEY, cloud_reasoning_effort="", cloud_http_referer=" ", cloud_app_title=" ",
    )
    monkeypatch.setattr(cloud_ai, "get_settings", lambda: s)
    post.return_value = completion("evet")
    assert cloud_ai.chat_completion([], model=MODEL) == "evet"
    kwargs = post.call_args.kwargs
    assert kwargs["timeout"] == 120
    assert kwargs["headers"] == {"Authorization": f"Bearer {KEY}", "Content-Type": "application/json"}
    assert kwargs["json"] == {"model": MODEL, "messages": [], "stream": False}


@pytest.mark.parametrize("body", [
    {}, {"choices": []}, {"choices": None}, {"choices": [{"message": {"content": None}}]},
    {"choices": [{"message": {"content": ""}}]}, {"choices": [{"message": {"content": "   "}}]},
    {"choices": [{"message": {"content": [{"type": "image_url"}]}}]},
])
def test_unexpected_completion_is_safe(post, body):
    post.return_value = httpx.Response(200, json=body, request=httpx.Request("POST", BASE))
    with pytest.raises(ValueError, match="Bulut API boş veya beklenmeyen içerik döndürdü"):
        cloud_ai.chat_completion([], model=MODEL, settings=Settings(_env_file=None, cloud_api_key=KEY))


def test_http_error_does_not_echo_key(post, caplog):
    post.side_effect = httpx.LocalProtocolError(f"Authorization: Bearer {KEY}")
    with pytest.raises(httpx.HTTPError) as error:
        cloud_ai.chat_completion([], model=MODEL, settings=Settings(_env_file=None, cloud_api_key=KEY))
    assert KEY not in str(error.value) and KEY not in caplog.text


@pytest.fixture
def session(db_session):
    db_session.add(Item(name="termos", detector_prompt="thermos"))
    db_session.commit()
    return db_session


@pytest.fixture
def cloud_llm(monkeypatch):
    s = Settings(_env_file=None, llm_provider="openai_compat", cloud_api_key=KEY, cloud_llm_model="text")
    monkeypatch.setattr(llm, "get_settings", lambda: s)
    monkeypatch.setattr(llm, "gpu_lock", Mock(side_effect=AssertionError("Bulut LLM GPU kilidi aldı")))
    return s


def test_cloud_answer_skips_gpu_and_strips_thinking(cloud_llm, session, post):
    post.return_value = completion("<think>gizli</think> Termosunu hiç görmedim.")
    result = llm.answer(session, "Termosum nerede?")
    assert result == {
        "answer": "Termosunu hiç görmedim.", "items": [1], "facts": "- termos: hiç görülmedi.", "evidences": [],
    }
    assert post.call_args.kwargs["timeout"] == 120
    assert post.call_args.kwargs["json"] == {
        "model": "text", "max_tokens": 256, "stream": False, "reasoning_effort": "none",
        "messages": [
            {"role": "system", "content": llm.SYSTEM},
            {"role": "user", "content": "Olgular:\n- termos: hiç görülmedi.\n\nSoru: Termosum nerede?"},
        ],
    }


def test_cloud_answer_uses_facts_on_empty_content(cloud_llm, session, post):
    post.return_value = completion("")
    result = llm.answer(session, "Termosum nerede?")
    assert result["answer"] == "(LLM'e ulaşılamadı: ValueError) - termos: hiç görülmedi."


@pytest.mark.parametrize("error", [httpx.ConnectError, KeyError, TypeError, ValueError])
def test_cloud_answer_safe_fallback(cloud_llm, session, monkeypatch, caplog, error):
    monkeypatch.setattr(cloud_ai, "chat_completion", Mock(side_effect=error(f"{KEY} gizli yanıt")))
    result = llm.answer(session, "Termosum nerede?")
    assert result["answer"] == f"(LLM'e ulaşılamadı: {error.__name__}) - termos: hiç görülmedi."
    assert result["facts"] == "- termos: hiç görülmedi."
    assert KEY not in str(result) + caplog.text
    assert "gizli yanıt" not in str(result) + caplog.text


def test_http_failure_does_not_expose_response_body(cloud_llm, session, post, caplog):
    post.return_value = httpx.Response(
        401, json={"error": f"gizli yanıt {KEY}"}, request=httpx.Request("POST", BASE),
    )
    result = llm.answer(session, "Termosum nerede?")
    assert result["answer"] == "(LLM'e ulaşılamadı: HTTPStatusError) - termos: hiç görülmedi."
    assert KEY not in str(result) + caplog.text
    assert "gizli yanıt" not in str(result) + caplog.text


@pytest.mark.parametrize("vlm_provider", ["ollama", "openai_compat"])
def test_default_llm_uses_ollama_even_with_cloud_vlm(vlm_provider, session, ollama_post, monkeypatch):
    post = ollama_post
    s = Settings(_env_file=None, vlm_provider=vlm_provider, cloud_api_key=KEY)
    monkeypatch.setattr(llm, "get_settings", lambda: s)
    lock = Mock(return_value=nullcontext())
    monkeypatch.setattr(llm, "gpu_lock", lock)
    post.return_value.json.return_value = {"message": {"content": "Yerel yanıt."}}
    assert llm.answer(session, "Termosum nerede?")["answer"] == "Yerel yanıt."
    lock.assert_called_once_with(required=True, wait_timeout=llm.GPU_WAIT_TIMEOUT)
    assert post.call_args.args == (f"{s.ollama_url}/api/chat",)
    assert "headers" not in post.call_args.kwargs
    body = post.call_args.kwargs["json"]
    assert body["model"] == s.llm_model and body["think"] is body["stream"] is False


def test_cloud_llm_alone_keeps_images_local(cloud_llm, ollama_post, monkeypatch):
    post = ollama_post
    monkeypatch.setattr(vlm, "get_settings", lambda: cloud_llm)
    post.return_value.json.return_value = {"message": {"content": "Yes."}}
    assert vlm.ask_on(Image.new("RGB", (40, 40)), Box(5, 5, 20, 20), "book", "desk") is True
    assert post.call_args.args == (f"{cloud_llm.ollama_url}/api/chat",)
    assert "headers" not in post.call_args.kwargs
    assert post.call_args.kwargs["json"]["messages"][0]["images"]


@pytest.fixture
def cloud_vlm(monkeypatch):
    s = Settings(_env_file=None, vlm_provider="openai_compat", cloud_api_key=KEY, cloud_vlm_model="vision")
    monkeypatch.setattr(vlm, "get_settings", lambda: s)
    return Image.new("RGB", (80, 60)), Box(10, 10, 50, 30)


def check_vision_request(post, prompt, max_tokens, size):
    post.assert_called_once()
    assert post.call_args.args == (f"{BASE}/chat/completions",)
    assert post.call_args.kwargs["timeout"] == 180
    body = post.call_args.kwargs["json"]
    url = body["messages"][0]["content"][1]["image_url"]["url"]
    assert body == {
        "model": "vision", "stream": False, "temperature": 0, "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": url}},
        ]}],
    }
    prefix, encoded = url.split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as sent:
        assert sent.format == "JPEG" and sent.size == size


@pytest.mark.parametrize(("answer", "expected"), [("Yes.", True), ("<think>gizli</think> no", False)])
def test_cloud_ask_on(cloud_vlm, post, answer, expected):
    image, box = cloud_vlm
    post.return_value = completion(answer)
    assert vlm.ask_on(image, box, "book", "desk") is expected
    check_vision_request(post, vlm.question("book", "desk"), 64, image.size)


@pytest.mark.parametrize(("answer", "expected"), [('["Nutuk"]', ["Nutuk"]), ("[]", [])])
def test_cloud_spines_send_only_crop_and_no_catalog(cloud_vlm, post, answer, expected):
    image, box = cloud_vlm
    post.return_value = completion(answer)
    assert vlm.read_book_spines(image, box, ["Nutuk"], pad_frac=0) == expected
    check_vision_request(post, vlm.spine_question(), 1024, (40, 20))


@pytest.mark.parametrize(("budget", "expected"), [(16, 64), (17, 1024), (2048, 2048)])
def test_cloud_vlm_token_limits(cloud_vlm, post, budget, expected):
    post.return_value = completion("ok")
    vlm._chat("jpeg", "soru", budget)
    assert post.call_args.kwargs["json"]["max_tokens"] == expected


@pytest.mark.parametrize("status", [401, 429])
def test_cloud_vlm_logs_only_http_error_class_and_status(cloud_vlm, post, caplog, status):
    post.return_value = httpx.Response(
        status, json={"error": f"gizli yanıt {KEY}"},
        request=httpx.Request("POST", BASE, headers={"Authorization": f"Bearer {KEY}"}),
    )
    assert vlm._chat("jpeg", "soru", 5) is None
    assert any(
        record.name == vlm.log.name and record.levelname == "WARNING"
        and "HTTPStatusError" in record.message and str(status) in record.message
        for record in caplog.records
    )
    assert KEY not in caplog.text and "gizli yanıt" not in caplog.text and BASE not in caplog.text


def test_cloud_vlm_retry_and_safe_failure(cloud_vlm, post, caplog):
    image, box = cloud_vlm
    post.side_effect = [httpx.ReadTimeout(KEY), completion("Yes.")]
    assert vlm.ask_on(image, box, "book", "desk") is True
    assert post.call_count == 2

    post.reset_mock()
    post.side_effect = [completion("   "), completion('["Nutuk"]')]
    assert vlm.read_book_spines(image, box, ["Nutuk"]) == ["Nutuk"]
    assert post.call_count == 2
    assert "ValueError" in caplog.text

    post.reset_mock()
    post.side_effect = httpx.ConnectError(KEY)
    assert vlm.read_book_spines(image, box, ["Nutuk"]) == []
    assert post.call_count == 2
    assert "Kitap sırtı okumasında VLM'den geçerli yanıt alınamadı" in caplog.text
    assert KEY not in caplog.text

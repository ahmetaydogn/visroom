"""A14. Gerçek sağlayıcıya bağlanmadan istekleri HTTP sınırında denetle."""

import base64
import io
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from PIL import Image
from rq.timeouts import JobTimeoutException

from app import cloud_ai, llm
from app.book_candidates import SpineLine
from app.config import Settings, get_settings
from app.spatial import Box
from app.worker import vlm

MAIN = ("https://main.example.org/v1", "test-main-key", "main-vision")
ITEM = ("https://item.example.org/v2", "test-item-key", "qwen/qwen3.7-flash")
TEXT = (*MAIN[:2], "main-text")
PHOTO = Image.new("RGB", (100, 100))
BOX = Box(25, 25, 75, 75)
FOUND = '{"found":true,"confidence":90,"box":[250,250,750,750]}'
SAME = '{"same":true}'


@pytest.fixture
def post(monkeypatch):
    for name, value in {
        "VLM_PROVIDER": "openai_compat", "LLM_PROVIDER": "openai_compat", "VLM_REFERENCE_SEARCH_ENABLED": "true",
        "CLOUD_API_BASE_URL": MAIN[0], "CLOUD_API_KEY": MAIN[1], "CLOUD_VLM_MODEL": MAIN[2],
        "CLOUD_LLM_MODEL": TEXT[2], "ITEM_VLM_BASE_URL": ITEM[0] + "/", "OPENROUTER_API_KEY": ITEM[1],
        "ITEM_VLM_MODEL": ITEM[2],
    }.items():
        monkeypatch.setenv(name, value)
    stub = Mock()
    monkeypatch.setattr(httpx, "post", stub)
    return stub


def reply(text):
    return httpx.Response(200, request=httpx.Request("POST", "https://example.org"), json={
        "choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 10, "completion_tokens": 2},
    })


def check_routes(post, *routes):
    assert post.call_count == len(routes)
    for call, (base, key, model) in zip(post.call_args_list, routes, strict=True):
        assert call.args == (base + "/chat/completions",)
        assert call.kwargs["headers"]["Authorization"] == f"Bearer {key}"
        assert call.kwargs["json"]["model"] == model
        assert MAIN[1] not in str(call.kwargs["json"]) and ITEM[1] not in str(call.kwargs["json"])


def ask():
    return vlm.ask_on(PHOTO, BOX, "cup", "desk")


def missing():
    return vlm.find_missing_items(PHOTO, ["cup"], ["desk"])


def search():
    return vlm.find_reference(PHOTO, "cup", [PHOTO])


def test_item_credentials_and_validation(post, monkeypatch):
    s = Settings()
    assert s.item_vlm_enabled
    for settings in (s, vlm._item_settings(s)):
        for key in (MAIN[1], ITEM[1]):
            assert key not in repr(settings) + str(settings) + settings.model_dump_json()
    with pytest.raises(ValueError, match="CLOUD_API_KEY") as error:
        Settings(cloud_api_key="")
    assert ITEM[1] not in str(error.value) + repr(error.value)
    for provider in ("ollama", "openai_compat"):
        with pytest.raises(ValueError, match="OPENROUTER_API_KEY") as error:
            Settings(vlm_provider=provider, openrouter_api_key=" \t")
        assert MAIN[1] not in str(error.value) + repr(error.value)
    monkeypatch.setenv("ITEM_VLM_MODEL", "  ")
    assert not Settings().item_vlm_enabled
    assert not Settings(openrouter_api_key="").item_vlm_enabled
    post.assert_not_called()


def test_provider_cannot_echo_its_key_in_successful_response(post, caplog):
    post.side_effect = [reply("yes " + ITEM[1]), reply("no"), reply("yanıt " + MAIN[1])]
    assert ask() is False
    with pytest.raises(ValueError) as error:
        llm._generate([{"role": "user", "content": "Kupa nerede?"}])
    check_routes(post, ITEM, MAIN, TEXT)
    for secret in (MAIN[1], ITEM[1]):
        assert secret not in str(error.value) + repr(error.value) + caplog.text


def test_header_encoding_error_hides_key(post):
    post.side_effect = UnicodeEncodeError("ascii", ITEM[1] + "ö", len(ITEM[1]), len(ITEM[1]) + 1, "geçersiz")
    with pytest.raises(ValueError, match="kodlama") as error:
        cloud_ai.chat_completion([], model=ITEM[2], settings=vlm._item_settings(get_settings()))
    assert ITEM[1] not in str(error.value) + repr(error.value)


def test_local_vision_stays_local_with_item_credentials(post, ollama_post, monkeypatch):
    monkeypatch.setenv("VLM_PROVIDER", "ollama")
    s = get_settings()
    assert not s.item_vlm_enabled
    ollama_post.return_value.json.side_effect = [{"message": {"content": t}} for t in ("no", "{}", FOUND, SAME)]
    assert ask() is False and missing() == {} and search() == BOX
    post.assert_not_called()
    assert ollama_post.call_count == 4
    for call in ollama_post.call_args_list:
        assert call.args == (s.ollama_url + "/api/chat",)
        assert call.kwargs["json"]["model"] == s.vlm_model and call.kwargs["timeout"] == 180
        assert "headers" not in call.kwargs


def test_disabling_only_model_restores_original_request(post, monkeypatch):
    post.side_effect = [reply("yes"), reply("{}"), reply(FOUND), reply(SAME)] * 2
    for model in (ITEM[2], ""):
        monkeypatch.setenv("ITEM_VLM_MODEL", model)
        get_settings.cache_clear()
        assert ask() and missing() == {} and search() == BOX
    # Onay iki düzende de aynı istekle ana modele gider.
    check_routes(post, ITEM, ITEM, ITEM, MAIN, MAIN, MAIN, MAIN, MAIN)
    for index, call in enumerate(post.call_args_list[4:]):
        original = call.kwargs["json"]
        assert call.kwargs["timeout"] == 180
        assert original == {
            "model": MAIN[2], "stream": False, "reasoning_effort": "none", "temperature": 0,
            "max_tokens": 64 if index == 0 else 1024, "messages": original["messages"],
        }
        separate = post.call_args_list[index].kwargs["json"]
        item = index < 3
        assert post.call_args_list[index].kwargs["timeout"] == (30 if item else 180)
        assert separate == {**original, "model": ITEM[2] if item else MAIN[2]}


def test_book_reading_cleanup_and_text_stay_on_main(post):
    post.side_effect = [reply("yes"), reply('["Gece"]'), reply('{"books":[]}'), reply("Masada."), reply("{}")]
    with vlm.vlm_budget(300):
        assert ask() is True
        assert vlm.read_book_spines(PHOTO, BOX, ["Gece"]) == ["Gece"]
        line = SpineLine("Gece", 1, 1, [0, 0, 100, 800], 0.9)
        assert vlm.clean_book_candidates([line], datetime(2026, 1, 1)) == []
        assert llm._generate([{"role": "user", "content": "Kupa nerede?"}]) == "Masada."
        assert missing() == {}
    check_routes(post, ITEM, MAIN, MAIN, TEXT, ITEM)
    assert [c.kwargs["timeout"] for c in post.call_args_list] == [30, 180, 180, 120, 30]


def failure(kind):
    message = f"gizli gövde {ITEM[1]}"
    if kind == "network":
        return httpx.ConnectError(message)
    if kind == "timeout":
        return httpx.ReadTimeout(message)
    if kind == "malformed":
        return reply("belirsiz")
    if kind == "empty":
        return reply("")
    return httpx.Response(kind, request=httpx.Request("POST", ITEM[0]), text=message)


@pytest.mark.parametrize("kind", ["network", "timeout", 402, 429, 503, 200, "empty", "malformed"])
@pytest.mark.parametrize("query,first,answers,expected", [
    (ask, [], ["no"], False),
    (missing, [], ['{"cup":"desk"}'], {"cup": "desk"}),
    (search, [], [FOUND, SAME], BOX),
])
def test_failure_switches_once(post, caplog, kind, query, first, answers, expected):
    post.side_effect = [*map(reply, first), failure(kind), *map(reply, answers)]
    with vlm.vlm_budget(300):
        assert query() == expected
    check_routes(post, *([ITEM] * (len(first) + 1)), *([MAIN] * len(answers)))
    calls = post.call_args_list
    assert calls[0].kwargs["json"]["messages"] == calls[len(first) + 1].kwargs["json"]["messages"]
    assert "gizli gövde" not in caplog.text and ITEM[1] not in caplog.text


def test_main_model_confirms_box_from_item_model(post):
    """Eşya modeli arar, ana model onaylar. Yedeğe geçince ana model kendi bulduğu kutuyu onaylar."""
    other = '{"found":true,"confidence":90,"box":[0,0,300,300]}'
    post.side_effect = [reply(FOUND), reply(SAME), reply("bozuk"), reply(other), reply(SAME)]
    usage = cloud_ai.TokenUsage()
    assert vlm.find_reference(PHOTO, "cup", [PHOTO], usage=usage) == BOX
    assert vlm.find_reference(PHOTO, "cup", [PHOTO], usage=usage) == Box(0, 0, 30, 30)
    assert usage.total == 60
    check_routes(post, ITEM, MAIN, ITEM, MAIN, MAIN)
    locate1, verify1, _, locate2, verify2 = [c.kwargs["json"]["messages"][0]["content"] for c in post.call_args_list]
    assert locate1 == locate2
    assert verify1[-2] != verify2[-2] and verify1[-1] == verify2[-1]
    assert verify1[-1]["text"] == (
        "Decide whether the CANDIDATE is the same individual cup as the REFERENCE, not just the same kind "
        "of object. First compare color, shape and proportions, lid or buttons, logo or pattern. "
        "Ignore differences explained by angle, distance, blur or lighting. "
        'Return ONLY JSON: {"differences": "short list of real differences or none", "same": true or false}'
    )


@pytest.mark.parametrize("query,answers,expected", [
    (ask, ["hayır"], False), (missing, ["{}"], {}),
    (search, ['{"found":false}'], None), (search, [FOUND.replace("90", "79")], None),
    (search, [FOUND, '{"same":false}'], None),
])
def test_valid_negative_stops_and_resets_failure_counter(post, query, answers, expected):
    post.side_effect = [failure(402), reply("no"), *map(reply, answers), failure("malformed"), reply("no"), reply("yes")]
    with vlm.vlm_budget(300):
        assert ask() is False
        assert query() == expected
        assert ask() is False
        assert ask() is True
    check_routes(post, ITEM, MAIN, ITEM, *([MAIN] * (len(answers) - 1)), ITEM, MAIN, ITEM)


def test_two_failures_disable_only_this_observation(post, caplog):
    post.side_effect = [
        failure(429), reply("yes"), failure("malformed"), reply('{"found":false}'),
        reply("{}"), reply("no"), reply(FOUND), reply(SAME), reply("yes"),
    ]
    with vlm.vlm_budget(300):
        assert ask() is True
        assert search() is None
        assert missing() == {} and ask() is False and search() == BOX
    with vlm.vlm_budget(300):
        assert ask() is True
    check_routes(post, ITEM, MAIN, ITEM, MAIN, MAIN, MAIN, MAIN, MAIN, ITEM)
    warnings = [r.message for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "ana model" in warnings[0]
    assert all(secret not in caplog.text for secret in (MAIN[1], ITEM[1], "gizli gövde"))


@pytest.mark.parametrize("query,first,routes", [
    (ask, [], [ITEM]), (missing, [], [ITEM]), (search, [], [ITEM]),
    (search, [FOUND], [ITEM, MAIN]), (search, ["bozuk", FOUND], [ITEM, MAIN, MAIN]),
    (ask, ["bozuk"], [ITEM, MAIN]), (missing, ["bozuk"], [ITEM, MAIN]),
])
def test_job_timeout_is_never_retried(post, query, first, routes):
    timeout = JobTimeoutException("iş süresi doldu")
    post.side_effect = [*map(reply, first), timeout]
    with pytest.raises(JobTimeoutException) as error:
        query()
    assert error.value is timeout
    check_routes(post, *routes)


@pytest.mark.parametrize("query", [ask, missing, search])
def test_failed_fallback_is_final_and_safe(post, query, caplog):
    post.side_effect = [failure("timeout"), httpx.ConnectError("gizli gövde " + MAIN[1])]
    if query is search:
        with pytest.raises(vlm.ReferenceSearchError) as error:
            query()
        assert MAIN[1] not in repr(error.value) and "gizli gövde" not in str(error.value)
    else:
        assert query() == ({} if query is missing else None)
    check_routes(post, ITEM, MAIN)
    assert all(secret not in caplog.text for secret in (MAIN[1], ITEM[1], "gizli gövde"))


@pytest.mark.parametrize("first,routes", [
    ([], [ITEM, MAIN]),  # yedek arama yinelenmez
    ([FOUND], [ITEM, MAIN, MAIN]),  # onay bozuk yanıtta bir kez yinelenir, eşya modeline dönmez
])
def test_bad_main_response_is_final(post, first, routes):
    post.side_effect = [*map(reply, first), failure("malformed"), failure("malformed")]
    with pytest.raises(vlm.ReferenceSearchError, match="geçerli yanıt"):
        search()
    check_routes(post, *routes)


def test_timeout_clamped_for_both_reference_steps_and_fallback(post, monkeypatch):
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(vlm, "time", SimpleNamespace(monotonic=lambda: clock.now))
    answers = iter(["bozuk", FOUND, "bozuk", SAME])

    def respond(*args, **kwargs):
        clock.now += 8
        return reply(next(answers))

    post.side_effect = respond
    with vlm.vlm_budget(35):
        assert search() == BOX
    check_routes(post, ITEM, MAIN, MAIN, MAIN)
    assert [c.kwargs["timeout"] for c in post.call_args_list] == [30, 27, 19, 11]


@pytest.mark.parametrize("query", [ask, missing, search])
def test_exhausted_budget_blocks_fallback(post, monkeypatch, query):
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(vlm, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def expire(*args, **kwargs):
        clock.now += 7
        raise httpx.ReadTimeout("süre doldu")

    post.side_effect = expire
    with vlm.vlm_budget(7):
        if query is search:
            with pytest.raises(vlm.ReferenceSearchError, match="süre bütçesi"):
                query()
        else:
            assert query() == ({} if query is missing else None)
        assert ask() is None
    check_routes(post, ITEM)
    assert post.call_args.kwargs["timeout"] == 7


def photo_size(call):
    data = call.kwargs["json"]["messages"][0]["content"][-2]["image_url"]["url"].split(",", 1)[1]
    with Image.open(io.BytesIO(base64.b64decode(data))) as image:
        return image.size


@pytest.mark.parametrize("size,item_size,main_size", [
    ((3456, 4608), (1024, 1376), (1536, 2048)),
    ((4000, 3000), (1376, 1024), (2048, 1536)),
    ((1000, 1500), (1000, 1500), (1000, 1500)),  # küçük fotoğraf büyütülmez
])
def test_only_item_model_gets_smaller_room_photo(post, size, item_size, main_size):
    """Yedeğe geçince ana model fotoğrafı eski boyutunda görür. Oransal kutu özgün fotoğrafa taşınır."""
    post.side_effect = [reply("bozuk"), reply(FOUND), reply(SAME), reply(FOUND), reply(SAME)]
    photo = Image.new("RGB", size)
    w, h = size
    expected = Box(w / 4, h / 4, w * 3 / 4, h * 3 / 4)
    for _ in range(2):
        assert vlm.find_reference(photo, "cup", [PHOTO]) == expected
    check_routes(post, ITEM, MAIN, MAIN, ITEM, MAIN)
    calls = post.call_args_list
    assert [photo_size(calls[i]) for i in (0, 1, 3)] == [item_size, main_size, item_size]
    assert photo_size(calls[2]) == photo_size(calls[4])  # onay kesiti iki yolda da aynı boyutta

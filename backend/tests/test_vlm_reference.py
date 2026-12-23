"""Referansla iki adımlı arama. Gerçek model veya ağ kullanılmaz."""

import base64
import io
import json
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from PIL import Image
from rq.timeouts import JobTimeoutException

from app import cloud_ai
from app.config import Settings, get_settings
from app.spatial import Box
from app.worker import vlm

FOUND = '{"found": true, "confidence": 80, "box": [250, 250, 750, 750]}'
SAME = '{"differences": "none", "same": true}'
MISSING = '{"found": false, "confidence": 0, "box": null}'


@pytest.fixture
def cloud(monkeypatch):
    settings = get_settings()
    settings.vlm_provider = "openai_compat"
    settings.vlm_reference_search_enabled = True
    settings.cloud_api_key = "test"
    post = Mock()
    monkeypatch.setattr(httpx, "post", post)
    return post


def response(text):
    return httpx.Response(
        200, request=httpx.Request("POST", "https://example.org"),
        json={"choices": [{"message": {"content": text}}],
              "usage": {"prompt_tokens": 101, "completion_tokens": 10, "total_tokens": 111}},
    )


def sent_image(part):
    assert part["type"] == "image_url"
    prefix, data = part["image_url"]["url"].split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    return Image.open(io.BytesIO(base64.b64decode(data, validate=True)))


def test_exact_prompts_and_images(cloud, monkeypatch):
    cloud.side_effect = [response(FOUND), response(SAME)]
    monkeypatch.setattr(vlm, "time", SimpleNamespace(monotonic=lambda: 10))
    refs = [Image.new("L", (1024, 512), i * 30) for i in range(7)]
    photo = Image.new("RGB", (3200, 1600), "white")
    photo.paste("black", (800, 400, 2400, 1200))
    usage = cloud_ai.TokenUsage()
    with vlm.vlm_budget(77):
        result = vlm.find_reference(photo, "water bottle", refs, usage=usage)
    assert result == Box(800, 400, 2400, 1200)
    assert usage == cloud_ai.TokenUsage(prompt=202, completion=20, total=222)
    find, verify = cloud.call_args_list
    for call, side in [(find, 512), (verify, 768)]:
        assert call.args[0] == get_settings().cloud_api_base_url + "/chat/completions"
        body = call.kwargs["json"]
        assert body["model"] == get_settings().cloud_vlm_model and body["stream"] is False
        assert body["temperature"] == 0 and body["max_tokens"] == 1024 and call.kwargs["timeout"] == 77
        message, = body["messages"]
        assert message["role"] == "user"
        intro, *images, label, scene, prompt = message["content"]
        assert len(images) == 4
        for value, part in zip((0, 60, 120, 180), images):
            with sent_image(part) as ref:
                assert ref.format == "JPEG" and ref.size == (side, side // 2)
                assert ref.getpixel((10, 10)) == (value,) * 3
                assert ref.quantization[0][0] == 3  # JPEG kalite 90
        with sent_image(scene) as image:
            assert image.format == "JPEG"
            assert image.size == ((2048, 1024) if call is find else (768, 384))
            assert image.getpixel((image.width // 2, image.height // 2))[0] < 5
            # Doğrulamada kesitin her kenarında %15 pay kalır.
            assert image.getpixel((image.width // 5, image.height // 2))[0] == (255 if call is find else 0)
        assert intro["type"] == label["type"] == prompt["type"] == "text"
        if call is find:
            assert intro["text"] == "REFERENCE: the user's own water bottle."
            assert label["text"] == "ROOM photo:"
            assert prompt["text"] == (
                "Is this SAME individual water bottle visible in the ROOM photo? The angle, distance and lighting may "
                "differ. Another water bottle of a different color, shape, brand or pattern does NOT count: compare "
                "the details. If you are not sure it is the same one, answer false. Return ONLY JSON: "
                '{"found": true or false, "confidence": 0-100, "box": [x1, y1, x2, y2]} where box is the object '
                "in the ROOM photo in 0-1000 normalized coordinates, or null if not found."
            )
        else:
            assert intro["text"] == "REFERENCE photo(s) of the user's own water bottle:"
            assert label["text"] == "CANDIDATE cut from another photo:"
            assert prompt["text"] == (
                "Decide whether the CANDIDATE is the same individual water bottle as the REFERENCE, not just the "
                "same kind of object. First compare color, shape and proportions, lid or buttons, logo or pattern. "
                "Ignore differences explained by angle, distance, blur or lighting. Return ONLY JSON: "
                '{"differences": "short list of real differences or none", "same": true or false}'
            )


def test_candidate_pad_and_clip(cloud):
    cloud.side_effect = [response('{"found":true,"confidence":100,"box":[0,0,400,600]}'), response(SAME)]
    img = Image.new("RGB", (500, 500))
    assert vlm.find_reference(img, "cup", [img]) == Box(0, 0, 200, 300)
    with sent_image(cloud.call_args.kwargs["json"]["messages"][0]["content"][-2]) as candidate:
        assert candidate.size == (230, 345)


@pytest.mark.parametrize("confidence, coords, expected", [
    (79, [0, 0, 1000, 1000], None),
    (80, [0, 0, 1000, 1000], Box(0, 0, 200, 100)),
    (80.5, [10, 20, 50, 100], Box(2, 2, 10, 10)),
    (100, [10, 20, 49.9, 100], None),
    (100, [10, 20, 50, 99.9], None),
])
def test_parse_reference_boundaries(confidence, coords, expected):
    text = json.dumps({"found": True, "confidence": confidence, "box": coords})
    assert vlm.parse_reference_box(text, (200, 100)) == expected


@pytest.mark.parametrize("change", [
    {"found": "true"}, {"found": 1}, {"confidence": True}, {"confidence": "80"}, {"confidence": 101},
    {"confidence": float("nan")}, {"box": None}, {"box": [1, 2, 3]}, {"box": [1, 2, 3, 4, 5]},
    {"box": [0, 5, 1001, 10]}, {"box": [-1, 5, 100, 30]}, {"box": [True, 5, 100, 300]},
    {"box": [0, 5, float("nan"), 300]}, {"box": [0, 5, 100, float("inf")]}, {"box": ["1", 5, 100, 300]},
    {"box": [800, 5, 500, 300]}, {"box": [1, 500, 600, 300]}, {"box": [5, 5, 5, 300]},
])
def test_invalid_reference_response(change):
    with pytest.raises(ValueError):
        vlm.parse_reference_box(json.dumps({**json.loads(FOUND), **change}), (1000, 1000))


@pytest.mark.parametrize("wrap", ["```json\n%s\n```", "```\n%s\n```", "Here is the result: %s", "<think>{}</think>%s"])
def test_json_in_code_block_or_sentence_is_read(wrap):
    assert vlm.parse_reference_match(wrap % SAME) is True
    assert vlm.parse_reference_box(wrap % FOUND, (1000, 1000)) == Box(250, 250, 750, 750)
    assert vlm.parse_reference_box(wrap % MISSING, (1000, 1000)) is None


@pytest.mark.parametrize("text", [
    '{"same":"true"}', '{"same":1}', '{"same":null}', "{}", "[]", "bozuk", None, "[" + SAME + "]", SAME + SAME, '{"same": true',
])
def test_match_requires_boolean(text):
    with pytest.raises(ValueError):
        vlm.parse_reference_match(text)


def search():
    img = Image.new("RGB", (100, 100))
    return vlm.find_reference(img, "thermos", [img])


@pytest.mark.parametrize("answers, accepted", [
    ([MISSING], False),
    ([FOUND.replace("80", "79")], False),
    ([FOUND, '{"same":false}'], False),
    (["bozuk", FOUND, "bozuk", SAME], True),
    (["", FOUND, "", SAME], True),
])
def test_retry_only_malformed_step(cloud, answers, accepted):
    cloud.side_effect = [response(answer) for answer in answers]
    assert search() == (Box(25, 25, 75, 75) if accepted else None)
    assert cloud.call_count == len(answers)


@pytest.mark.parametrize("answers", [
    ["bozuk", "bozuk"],
    [FOUND, "bozuk", "bozuk"],
    [FOUND.replace("true", '"true"')] * 2,
    [FOUND, '{"same": "true"}', '{"same": "true"}'],
])
def test_malformed_reply_after_retry_is_not_a_negative(cloud, answers):
    cloud.side_effect = [response(answer) for answer in answers]
    with pytest.raises(vlm.ReferenceSearchError, match="geçerli yanıt"):
        search()
    assert cloud.call_count == len(answers)


@pytest.mark.parametrize("step", [1, 2])
def test_network_error_skips_item(cloud, caplog, step):
    cloud.side_effect = [response(FOUND)] * (step - 1) + [httpx.ConnectError("gizli bilgi")]
    with pytest.raises(vlm.ReferenceSearchError, match="ConnectError") as exc:
        search()
    assert cloud.call_count == step and "gizli" not in caplog.text + str(exc.value)


def test_job_timeout_propagates(cloud):
    cloud.side_effect = JobTimeoutException()
    with pytest.raises(JobTimeoutException):
        search()


@pytest.mark.parametrize("seconds, calls", [(0, 0), (1, 1), (2, 2), (3, 2)])
def test_deadline_even_after_final_response(cloud, seconds, calls, monkeypatch):
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(vlm, "time", SimpleNamespace(monotonic=lambda: clock.now))

    def post(*args, **kwargs):
        clock.now += 1
        return response(FOUND if clock.now == 1 else SAME)

    cloud.side_effect = post
    with vlm.vlm_budget(seconds):
        if seconds == 3:
            assert search() == Box(25, 25, 75, 75)
        else:
            with pytest.raises(vlm.ReferenceSearchError, match="süre bütçesi"):
                search()
    assert cloud.call_count == calls
    assert [c.kwargs["timeout"] for c in cloud.call_args_list] == [seconds - i for i in range(calls)]


@pytest.mark.parametrize("provider, enabled", [("ollama", True), ("openai_compat", False)])
def test_no_implicit_upload(cloud, ollama_post, monkeypatch, provider, enabled):
    monkeypatch.delenv("VLM_REFERENCE_SEARCH_ENABLED", raising=False)
    assert Settings().vlm_reference_search_enabled is False
    get_settings().vlm_provider = provider
    get_settings().vlm_reference_search_enabled = enabled
    monkeypatch.setattr(vlm, "_encode", Mock())
    assert search() is None
    vlm._encode.assert_not_called()
    cloud.assert_not_called()
    ollama_post.assert_not_called()

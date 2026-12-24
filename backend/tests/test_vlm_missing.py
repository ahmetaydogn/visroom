"""Eksik eşya taraması için ağ ve GPU gerektirmeyen testler."""

import base64
import io
import json
from unittest.mock import Mock

import httpx
import pytest
from PIL import Image

from app import degerlendir
from app.config import Settings
from app.models import (
    Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting, Stack, StackMember,
)
from app.spatial import Box
from app.worker import pipeline, vlm
from app.worker.vision import Detection


def test_missing_settings(monkeypatch):
    monkeypatch.delenv("VLM_MISSING_ITEMS_ENABLED", raising=False)
    monkeypatch.delenv("VIDEO_MAX_MISSING_VLM_FRAMES", raising=False)
    assert Settings().vlm_missing_items_enabled is False
    assert Settings().video_max_missing_vlm_frames == 5
    monkeypatch.setenv("VLM_MISSING_ITEMS_ENABLED", "true")
    monkeypatch.setenv("VIDEO_MAX_MISSING_VLM_FRAMES", "0")
    assert Settings().vlm_missing_items_enabled is True
    assert Settings().video_max_missing_vlm_frames == 0


@pytest.mark.parametrize("text, expected", [
    ('{"headphones":"desk","Watch":"Table"}', {"headphones": "desk", "Watch": "Table"}),
    ("{}", {}),
    ('<think>{"Watch":"Table"}</think> {"headphones": "desk"}', {"headphones": "desk"}),
    ('```json\n{"WATCH":"tAbLe"}\n```', {"Watch": "Table"}),
    ('{"headphones":"DESK","phone":"desk","watch":"shelf"}', {"headphones": "desk"}),
    ('{"phone":"desk","Watch":"shelf"}', {}),
    ("", None),
    ("yanıt yok", None),
    ('<think>{"headphones":"desk"}', None),
    ('{"headphones":"desk"', None),
    ("{bad}", None),
    ("[]", None),
    ('[{"headphones":"desk"}]', None),
    ('"{}"', None),
    ('{"headphones":"desk","Watch":null}', None),
    ('{"headphones":1}', None),
    ('{"headphones":["desk"]}', None),
])
def test_parse_missing_items(text, expected):
    assert vlm.parse_missing_items(text, ["headphones", "Watch"], ["desk", "Table"]) == expected


@pytest.mark.parametrize("items, anchors", [([], ["desk"]), (["pen"], [])])
def test_empty_candidates_skip_encoding_and_chat(items, anchors, monkeypatch):
    monkeypatch.setattr(vlm, "_encode", Mock())
    monkeypatch.setattr(vlm, "_chat", Mock())
    assert vlm.find_missing_items(Image.new("RGB", (8, 8)), items, anchors) == {}
    vlm._encode.assert_not_called()
    vlm._chat.assert_not_called()


@pytest.mark.parametrize("answers, expected", [
    (["{}", '{"pen":"desk"}'], {}),
    (["bozuk", '{"pen":"desk"}'], {"pen": "desk"}),
])
def test_retry_only_invalid_response(answers, expected, monkeypatch):
    monkeypatch.setattr(vlm, "_encode", Mock(return_value="jpeg"))
    chat = Mock(side_effect=answers)
    monkeypatch.setattr(vlm, "_chat", chat)
    assert vlm.find_missing_items(Image.new("RGB", (8, 8)), ["pen"], ["desk"]) == expected
    assert chat.call_count == (2 if expected else 1)
    vlm._encode.assert_called_once()
    assert chat.call_args.args == ("jpeg", vlm.missing_items_question(["pen"], ["desk"]), 256)


def test_invalid_json_exhausts_retries(monkeypatch, caplog):
    monkeypatch.setattr(vlm, "_chat", Mock(return_value='{"pen":'))
    assert vlm.find_missing_items(Image.new("RGB", (8, 8)), ["pen"], ["desk"], retries=2) == {}
    assert vlm._chat.call_count == 3
    assert "Eksik eşya taramasında VLM'den geçerli yanıt alınamadı" in caplog.text


@pytest.mark.parametrize("status", [402, 429, None])
def test_missing_request_failure(status, monkeypatch, caplog):
    settings = Settings(vlm_provider="openai_compat", cloud_api_key="gizli-anahtar")
    monkeypatch.setattr(vlm, "get_settings", lambda: settings)
    post = Mock()
    if status:
        post.return_value = httpx.Response(
            status, text="gizli yanıt", request=httpx.Request("POST", settings.cloud_api_base_url),
        )
    else:
        post.side_effect = httpx.ConnectError("gizli yanıt")
    monkeypatch.setattr(httpx, "post", post)
    assert vlm.find_missing_items(Image.new("RGB", (8, 8)), ["pen"], ["desk"]) == {}
    assert post.call_count == 2
    assert "Eksik eşya taramasında VLM'den geçerli yanıt alınamadı" in caplog.text
    assert "gizli" not in caplog.text


@pytest.mark.parametrize("provider", ["ollama", "openai_compat"])
def test_missing_items_payload(provider, monkeypatch, ollama_post):
    settings = Settings(vlm_provider=provider, cloud_api_key="örnek", cloud_vlm_model="vision")
    monkeypatch.setattr(vlm, "get_settings", lambda: settings)
    post = ollama_post if provider == "ollama" else Mock()
    if provider == "openai_compat":
        monkeypatch.setattr(httpx, "post", post)
    response = {"content": '{"watch":"desk"}'}
    post.return_value.json.return_value = (
        {"message": response} if provider == "ollama" else {"choices": [{"message": response}]}
    )
    img = Image.new("RGB", (2048, 1024))
    items, anchors = ["watch", "headphones"], ["desk", "table"]
    assert vlm.find_missing_items(img, items, anchors) == {"watch": "desk"}
    post.assert_called_once()
    body = post.call_args.kwargs["json"]
    assert body["stream"] is False
    message, = body["messages"]
    assert message["role"] == "user"
    prompt = vlm.missing_items_question(items, anchors)
    assert json.dumps(items) in prompt and json.dumps(anchors) in prompt
    if provider == "ollama":
        assert post.call_args.args == (f"{settings.ollama_url}/api/chat",)
        assert body["model"] == settings.vlm_model and body["think"] is False
        assert body["options"] == {"temperature": 0, "num_predict": 256}
        assert message["content"] == prompt
        encoded, = message["images"]
    else:
        assert post.call_args.args == (f"{settings.cloud_api_base_url}/chat/completions",)
        assert body["model"] == settings.cloud_vlm_model
        assert body["max_tokens"] == 1024 and body["temperature"] == 0
        question, photo = message["content"]
        assert question == {"type": "text", "text": prompt}
        assert photo["type"] == "image_url"
        prefix, encoded = photo["image_url"]["url"].split(",", 1)
        assert prefix == "data:image/jpeg;base64"
    with Image.open(io.BytesIO(base64.b64decode(encoded, validate=True))) as sent:
        assert sent.format == "JPEG" and sent.size == (vlm.MAX_SIDE, vlm.MAX_SIDE // 2)


DESK = Detection("desk", Box(0, 50, 100, 100), 0.9)
SHELF = Detection("shelf", Box(120, 0, 190, 100), 0.8)
OFF_DESK = Box(180, 0, 195, 15)


@pytest.fixture
def scene(db_session, monkeypatch):
    settings = Settings(max_image_side=200, support_prompts=[], vlm_enabled=False, vlm_missing_items_enabled=True)
    room = Room(name="oda")
    desk = Anchor(room=room, name="masa", detector_prompt="desk, table")
    shelf = Anchor(room=room, name="kitaplık", detector_prompt="shelf", shelf_levels=3)
    item = Item(name="kulaklık", detector_prompt="Headphones, headset")
    db_session.add_all([desk, shelf, item])
    db_session.flush()
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path="oda.jpg")
    db_session.add(obs)
    db_session.commit()
    v = Mock()
    v.depth_map.return_value = None
    v.detect.return_value = [DESK]
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", Mock())
    monkeypatch.setattr(pipeline, "open_image", Mock(return_value=Image.new("RGB", (400, 200))))
    monkeypatch.setattr(pipeline, "ask_on", Mock(return_value=False))
    monkeypatch.setattr(pipeline, "read_book_spines", Mock(return_value=[]))

    def scan(image, items, anchors):
        v.unload.assert_called_once()
        return {"headphones": "desk"}

    monkeypatch.setattr(pipeline, "find_missing_items", Mock(side_effect=scan))
    return obs, desk, item, v, settings


@pytest.mark.parametrize("enabled", [False, True])
def test_photo_only_missing_items_needs_unload(scene, db_session, enabled):
    obs, desk, item, v, settings = scene
    settings.vlm_missing_items_enabled = enabled
    pipeline._process(db_session, obs)
    if not enabled:
        pipeline.find_missing_items.assert_not_called()
        v.unload.assert_not_called()
        assert db_session.query(Sighting).count() == 0
        return
    pipeline.find_missing_items.assert_called_once_with(v.detect.call_args.args[0], ["headphones"], ["desk"])
    sg = db_session.query(Sighting).one()
    assert (sg.observation_id, sg.item_id, sg.anchor_id) == (obs.id, item.id, desk.id)
    assert sg.relation == Relation.on and sg.detail == {"source": "vlm_missing"}
    assert sg.bbox is None and sg.confidence == 0.65


@pytest.mark.parametrize("last_room", [None, "aynı", "başka"])
def test_missing_search_cannot_move_unreferenced_item(scene, db_session, last_room):
    obs, desk, item, _, _ = scene
    if last_room:
        previous = desk if last_room == "aynı" else Anchor(room=Room(name="Salon"), name="Masa", detector_prompt="desk")
        db_session.add(previous)
        db_session.flush()
        note = Observation(room_id=previous.room_id, source=ObservationSource.manual)
        db_session.add(note)
        db_session.flush()
        db_session.add(Sighting(item=item, observation_id=note.id, anchor=previous, relation=Relation.on))
        db_session.commit()

    pipeline._process(db_session, obs)
    rows = db_session.query(Sighting).filter_by(observation_id=obs.id).all()
    if last_room == "başka":
        pipeline.find_missing_items.assert_not_called()
        assert not rows and db_session.query(Sighting).one().anchor_id == previous.id
    else:
        pipeline.find_missing_items.assert_called_once()
        assert pipeline.find_missing_items.call_args.args[1:] == (["headphones"], ["desk"])
        assert [(sg.item_id, sg.anchor_id) for sg in rows] == [(item.id, desk.id)]


def test_photo_excludes_seen_referenced_books_and_shared_prompts(scene, db_session):
    obs, _, _, v, settings = scene
    settings.vlm_enabled = True
    stack = Stack(name="yığın", members=[StackMember(position=1, item=Item(name="Devlet", detector_prompt="novel"))])
    ref = ItemReference(image_path="ref.jpg", embedding=[1.0] * settings.embed_dim)
    db_session.add_all([
        stack, Item(name="Nutuk", detector_prompt="book"),
        Item(name="termos", detector_prompt="thermos", references=[ref]),
        Item(name="çanta", detector_prompt="bag", references=[ItemReference(image_path="yeni.jpg")]),
        Item(name="kalem", detector_prompt="pen"), Item(name="defter", detector_prompt="open notebook, notebook"),
        Item(name="kupa", detector_prompt="mug, cup"), Item(name="bardak", detector_prompt="glass, cup"),
        Item(name="boş", detector_prompt=" , "),
    ])
    # Kalem masadan uzak, konumu belirsiz kalsa da ikinci kez sorulmaz.
    v.detect.return_value = [DESK, Detection("pen", OFF_DESK, 0.8)]
    pipeline._process(db_session, obs)
    pipeline.find_missing_items.assert_called_once()
    image, labels, anchors = pipeline.find_missing_items.call_args.args
    assert image.size == (200, 100)
    assert labels == ["headphones", "open notebook"] and anchors == ["desk"]
    assert db_session.query(Sighting).one().detail == {"source": "vlm_missing"}


def test_photo_skips_ambiguous_anchors_and_shelves(scene, db_session):
    obs, _, _, v, _ = scene
    db_session.add(Anchor(room_id=obs.room_id, name="ikinci masa", detector_prompt="Desk, work table"))
    v.detect.return_value = [DESK, SHELF]
    pipeline._process(db_session, obs)
    pipeline.find_missing_items.assert_not_called()
    assert db_session.query(Sighting).count() == 0


@pytest.mark.parametrize("enabled", [False, True])
def test_photo_after_verification_and_spines(scene, db_session, enabled):
    obs, _, _, v, settings = scene
    settings.vlm_enabled = True
    settings.vlm_missing_items_enabled = enabled
    db_session.add_all([Item(name="kupa", detector_prompt="cup"), Item(name="Nutuk", detector_prompt="book")])
    v.detect.return_value = [DESK, SHELF, Detection("cup", Box(10, 50, 40, 95), 0.8)]
    order = Mock()
    order.attach_mock(v.unload, "unload")
    order.attach_mock(pipeline.ask_on, "verify")
    order.attach_mock(pipeline.read_book_spines, "read")
    order.attach_mock(pipeline.find_missing_items, "scan")
    pipeline._process(db_session, obs)
    expected = ["unload", "verify", "read", "read", "read"]
    if enabled:
        expected.append("scan")
        assert pipeline.find_missing_items.call_args.args[1:] == (["headphones"], ["desk"])
    assert [call[0] for call in order.mock_calls] == expected


@pytest.mark.parametrize("enabled, limit", [(True, 2), (True, 0), (False, 5)])
def test_video_limits_sharp_frames_and_consolidates(scene, db_session, monkeypatch, enabled, limit):
    obs, desk, item, v, settings = scene
    obs.source = ObservationSource.video
    settings.vlm_missing_items_enabled = enabled
    settings.video_max_missing_vlm_frames = limit
    # En net üç karede sırasıyla yalnızca raf var, çapa yok veya eşya zaten bulundu.
    frames = [Image.new("RGB", (200, 100), (score, 0, 0)) for score in (90, 10, 80, 20, 70, 30)]
    monkeypatch.setattr(pipeline, "extract_keyframes", Mock(return_value=frames))
    monkeypatch.setattr(pipeline, "sharpness_score", lambda image: image.getpixel((0, 0))[0])
    main = [
        [SHELF], [DESK], [], [DESK], [DESK, Detection("headset", OFF_DESK, 0.8)], [DESK],
    ]
    v.detect.side_effect = [result for frame in main for result in (frame, [])]
    pipeline._process_video(db_session, obs)
    assert [c.kwargs for c in v.detect.call_args_list] == [{}, {"imgsz": 640}] * len(frames)
    if not enabled or not limit:
        pipeline.find_missing_items.assert_not_called()
        assert db_session.query(Sighting).count() == 0
        return
    assert [c.args[0] for c in pipeline.find_missing_items.call_args_list] == [frames[5], frames[3]]
    sg = db_session.query(Sighting).one()
    assert (sg.item_id, sg.anchor_id, sg.relation) == (item.id, desk.id, Relation.on)
    assert sg.detail == {"source": "vlm_missing", "video_frames": 2, "video_total_frames": 6}


@pytest.mark.parametrize("use_vlm", [False, True])
@pytest.mark.parametrize("use_missing", [False, True])
def test_evaluation_reports_coverage_and_unexpected_items(tmp_path, monkeypatch, capsys, use_vlm, use_missing):
    labels = {
        "_esyalar": {"cup": "kupa", "headphones": "kulaklık", "notebook": "defter",
                     "watch": "saat", "microphone": "mikrofon"},
        "_istemler": {"notebook": "open notebook, notebook"},
        "masa.jpg": {"cup": "on", "headphones": "on", "notebook": "not_on", "watch": "on"},
        "oda.jpg": {"headphones": "on"},
    }
    (tmp_path / "beklenen.json").write_text(json.dumps(labels), encoding="utf-8")
    image = Image.new("RGB", (200, 100))
    v = Mock()
    v.depth_map.return_value = None
    v.detect.side_effect = [[DESK, Detection("cup", Box(10, 50, 40, 95), 0.8)], [], [], [], [], []]
    monkeypatch.setattr(degerlendir, "Vision", lambda: v)
    monkeypatch.setattr(degerlendir, "open_image", Mock(return_value=image))
    monkeypatch.setattr(degerlendir, "_draw", Mock())
    monkeypatch.setattr(degerlendir, "ask_on", Mock(return_value=True))
    # Ölçümde yalnızca komut satırı bayrağı geçerlidir.
    monkeypatch.setattr(degerlendir.get_settings(), "vlm_missing_items_enabled", not use_missing)

    def scan(image, items, anchors):
        v.unload.assert_called_once()
        return {"headphones": "desk", "open notebook": "desk", "microphone": "desk"}

    monkeypatch.setattr(degerlendir, "find_missing_items", Mock(side_effect=scan))
    degerlendir.evaluate(tmp_path, use_vlm=use_vlm, use_vlm_missing=use_missing)
    assert [c.kwargs for c in v.detect.call_args_list] == [{}, {}, {"imgsz": 640}] * 2
    out = capsys.readouterr().out
    assert "Konum doğruluğu (geometri): 0/1" in out
    assert ("Konum doğruluğu (geometri + VLM): 1/1" in out) == use_vlm
    assert degerlendir.ask_on.call_count == int(use_vlm)
    assert v.unload.call_count == int(use_vlm or use_missing)
    if not use_missing:
        degerlendir.find_missing_items.assert_not_called()
        assert "eksik eşya" not in out and "kapsama" not in out
        return
    degerlendir.find_missing_items.assert_called_once_with(
        image, ["headphones", "microphone", "open notebook", "watch"], ["desk"],
    )
    assert "kulaklık — kurtarıldı (on)" in out
    assert "defter — yanlış on (beklenen not_on)" in out
    assert "mikrofon — beklenmeyen on (etiketsiz, olası YP)" in out
    assert "yeni beklenmeyen / olası YP: 1" in out
    assert f"Toplam kapsama doğruluğu (tüm beklenenler): {1 + int(use_vlm)}/5" in out


def test_evaluation_preserves_items_with_same_primary_prompt(tmp_path, monkeypatch, capsys):
    labels = {
        "_esyalar": {"red cup": "kırmızı kupa", "blue cup": "mavi kupa"},
        "_istemler": {"red cup": "cup, red mug", "blue cup": "cup, blue mug"},
        "masa.jpg": {"red cup": "on"},
    }
    (tmp_path / "beklenen.json").write_text(json.dumps(labels), encoding="utf-8")
    image = Image.new("RGB", (200, 100))
    v = Mock()
    v.depth_map.return_value = None
    v.detect.side_effect = [[DESK], [], []]
    monkeypatch.setattr(degerlendir, "Vision", lambda: v)
    monkeypatch.setattr(degerlendir, "open_image", Mock(return_value=image))
    monkeypatch.setattr(degerlendir, "_draw", Mock())
    scan = Mock(return_value={"red cup": "desk"})
    monkeypatch.setattr(degerlendir, "find_missing_items", scan)
    degerlendir.evaluate(tmp_path, use_vlm_missing=True)
    assert [c.kwargs for c in v.detect.call_args_list] == [{}, {}, {"imgsz": 640}]
    scan.assert_called_once_with(image, ["blue cup", "red cup"], ["desk"])
    assert "Toplam kapsama doğruluğu (tüm beklenenler): 1/1" in capsys.readouterr().out

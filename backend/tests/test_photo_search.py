"""Kelimeyle bulunamayan eşyayı referans fotoğrafıyla arama. GPU, ağ ve gerçek model gerekmez."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from app.config import Settings, get_settings
from app.models import Anchor, Item, ItemReference, Observation, ObservationSource, Relation, Room, Sighting
from app.spatial import Box
from app.worker import pipeline, vision
from app.room_setup import PADDING
from app.worker.photo_search import (
    BACKGROUND, CROP_PADDING, MATCH_DISTANCE, MAX_ITEMS, REFERENCE_SCALE, isolate, object_patches, patch_distance,
    place_reference,
)
from app.worker.vision import Detection, JobTimeoutException

SIZE = (200, 120)
RIGHT, LEFT = np.eye(3)[[0]], np.eye(3)[[1]]  # birbirine dik yamalar: aynı eşya 0, farklı eşya 1 uzaklıkta


def test_enabled_by_default_and_local(monkeypatch):
    monkeypatch.delenv("PHOTO_SEARCH_ENABLED")
    settings = Settings()
    assert settings.photo_search_enabled and settings.vlm_provider == "ollama"


def test_isolate_grays_background_only_with_usable_mask():
    image = Image.new("RGB", SIZE, "red")
    mask = np.zeros((120, 200), dtype=bool)
    mask[20:60, 20:60] = True
    piece = isolate(image, Box(0, 0, 80, 80, mask=mask))
    assert piece.size == (80, 80)
    assert piece.getpixel((30, 30)) == (255, 0, 0) and piece.getpixel((70, 70)) == (BACKGROUND,) * 3
    tiny = np.zeros_like(mask)
    tiny[0:5, 0:5] = True
    for unusable in (None, tiny, mask[:50]):
        assert isolate(image, Box(0, 0, 80, 80, mask=unusable)).getextrema() == ((255, 255), (0, 0), (0, 0))
    assert isolate(image, Box(-50, 10, -5, 40)) is None and isolate(image, Box(190, 0, 260, 20)).size == (10, 20)


def test_place_reference_shrinks_only_frame_filling_objects():
    room = Image.new("RGB", (1000, 800), "white")
    small = Box(100, 100, 250, 200)
    assert place_reference(room, small, 1280) == (room, small)
    canvas, box = place_reference(room, Box(100, 200, 700, 500), 1280)
    assert canvas.size == (1280, 1280) and box.w == pytest.approx(1280 * REFERENCE_SCALE) and box.w == pytest.approx(2 * box.h)
    assert canvas.getpixel((5, 5)) == (BACKGROUND,) * 3 and canvas.getpixel((round(box.x1), round(box.y1))) == (255,) * 3


def test_place_reference_removes_setup_padding():
    assert CROP_PADDING == PADDING
    crop = Image.new("RGB", (124, 248), "white")  # 100 × 200 eşya, her yanda %12 pay
    _, box = place_reference(crop, Box(0, 0, 124, 248), 1000)
    assert (box.w, box.h) == (pytest.approx(500 * REFERENCE_SCALE), pytest.approx(1000 * REFERENCE_SCALE))
    assert (box.x1 + box.x2) / 2 == pytest.approx(500, abs=1)


def test_object_patches_skip_background_and_padding():
    square = Image.new("RGB", (64, 64), (BACKGROUND,) * 3)
    square.paste("blue", (0, 0, 32, 64))
    grid = object_patches(square, 4).reshape(4, 4)
    assert grid[:, :2].all() and not grid[:, 2:].any()
    assert object_patches(Image.new("RGB", (64, 64), (BACKGROUND,) * 3), 4).all()  # gri eşyada bütün yamalar kalır


def test_patch_distance_is_symmetric_and_punishes_unmatched_parts():
    same, other = np.eye(4)[:2], np.eye(4)[2:]
    assert patch_distance(same, same) == pytest.approx(0) and patch_distance(same, other) == pytest.approx(1)
    partial = np.eye(4)[:1]
    assert patch_distance(same, partial) == pytest.approx(patch_distance(partial, same)) == pytest.approx(0.25)


@pytest.fixture
def scene(db_session, monkeypatch):
    """Masa ve üstündeki termos. Kelimeyle yalnızca masa bulunuyor, termosun yerini fotoğrafı gösteriyor."""
    settings = get_settings()
    settings.photo_search_enabled, settings.vlm_enabled = True, False
    root = pipeline.Path(settings.media_dir)
    root.mkdir()
    room = Room(name="oda")
    desk = Anchor(room=room, name="masa", detector_prompt="desk")
    db_session.add_all([room, desk])
    db_session.flush()

    def item(name, *, prompt="thermos", bbox=(10, 10, 60, 90), embedding=True):
        path = root / f"{name}.png"
        Image.new("RGB", SIZE, "green").save(path)
        row = Item(name=name, detector_prompt=prompt, references=[ItemReference(
            image_path=str(path), bbox=list(bbox) if bbox else None, embedding=[1.0] + [0.0] * 383 if embedding else None)])
        db_session.add(row)
        db_session.commit()
        return row

    photo = root / "oda.png"
    Image.new("RGB", SIZE, "white").save(photo)
    obs = Observation(room_id=room.id, source=ObservationSource.photo, image_path=str(photo))
    db_session.add(obs)
    db_session.commit()
    mask = np.zeros((120, 200), dtype=bool)
    mask[60:120, 0:200] = True
    v = Mock()
    v.detect.side_effect = lambda image, prompts, **kwargs: [
        Detection("desk", Box(0, 60, 200, 120, mask=mask), .9)] if "desk" in prompts else []
    v.embed.side_effect = lambda crops: [[0.0, 1.0] + [0.0] * 382 for _ in crops]
    v.depth_map.return_value = None
    v.learn_references.side_effect = lambda refs: {i: [image for image, _ in photos] for i, photos in refs.items()}
    v.detect_references.return_value = []
    monkeypatch.setattr(pipeline, "_vision", v)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", Mock())
    result = SimpleNamespace(v=v, item=item, obs=obs, room=room, desk=desk, s=settings, session=db_session, features={})

    def feature(pieces):
        return [result.features.get(piece.size, RIGHT) for piece in pieces]

    v.object_features.side_effect = feature

    def run():
        pipeline._process_photo(db_session, obs, [])
        db_session.commit()
        return db_session.query(Sighting).order_by(Sighting.item_id).all()

    result.run = run
    return result


def seen(item, box=(90, 40, 110, 80), conf=.5):
    return Detection(str(item.id), Box(*box), conf)


def test_photo_match_is_placed_by_geometry(scene):
    item = scene.item("termos")
    scene.v.detect_references.return_value = [seen(item)]
    row, = scene.run()
    assert (row.item_id, row.anchor_id, row.relation) == (item.id, scene.desk.id, Relation.on)
    assert row.detail["source"] == "photo" and row.detail["match_distance"] == 0 and row.confidence == 1
    assert row.bbox == [90, 40, 110, 80]
    (image, box), = scene.v.learn_references.call_args.args[0][item.id]
    assert image.size == SIZE and (box.x1, box.y2) == (10, 90)
    order = [name for name, *_ in scene.v.method_calls]
    assert order.index("unload_embedder") < order.index("learn_references") < order.index("detect_references")
    assert "unload_detector" in order[order.index("detect_references"):order.index("object_features")]


@pytest.mark.parametrize("distance, found", [(MATCH_DISTANCE - .01, True), (MATCH_DISTANCE + .01, False)])
def test_threshold_decides_identity(scene, distance, found):
    item = scene.item("termos")
    scene.v.detect_references.return_value = [seen(item)]
    scene.features[(20, 40)] = np.array([[1 - distance, (1 - (1 - distance) ** 2) ** .5, 0]])
    assert bool(scene.run()) is found


def test_known_items_boxes_and_furniture_are_left_alone(scene):
    item = scene.item("termos")
    scene.v.detect_references.return_value = [seen(item, (0, 60, 200, 120))]
    assert not scene.run()  # masanın kendi kutusu
    scene.v.object_features.reset_mock()
    scene.v.detect.side_effect = lambda image, prompts, **kwargs: [Detection("thermos", Box(90, 40, 110, 80), .9)]
    scene.v.embed.side_effect = lambda crops: [[1.0] + [0.0] * 383 for _ in crops]
    scene.v.learn_references.reset_mock()
    scene.run()
    scene.v.learn_references.assert_not_called()  # kelimeyle tanındı


def test_one_box_goes_to_closest_item(scene):
    first, second = scene.item("termos"), scene.item("bardak", prompt="cup")
    scene.v.learn_references.side_effect = lambda refs: {
        first.id: [Image.new("RGB", (7, 7))], second.id: [Image.new("RGB", (9, 9))]}
    scene.features[(7, 7)] = LEFT
    scene.v.detect_references.return_value = [seen(first), seen(second, (91, 40, 111, 80))]
    assert [row.item_id for row in scene.run()] == [second.id]


@pytest.mark.parametrize("change", ["off", "book", "no_box", "no_embedding", "missing_file"])
def test_search_needs_usable_reference(scene, change):
    options = {"book": dict(prompt="book"), "no_box": dict(bbox=None), "no_embedding": dict(embedding=False)}.get(change, {})
    item = scene.item("termos", **options)
    scene.s.photo_search_enabled = change != "off"
    if change == "missing_file":
        pipeline.Path(item.references[0].image_path).unlink()
    scene.v.detect_references.return_value = [seen(item)]
    assert not scene.run()
    scene.v.learn_references.assert_not_called()


def test_limit_prefers_items_of_this_room(scene):
    items = [scene.item(f"eşya{i:02}") for i in range(MAX_ITEMS + 2)]
    scene.session.add(Sighting(item_id=items[-1].id, observation_id=scene.obs.id, anchor_id=scene.desk.id,
                               relation=Relation.on, confidence=1, seen_at=pipeline.datetime(2025, 1, 1)))
    scene.session.commit()
    scene.run()
    searched = list(scene.v.learn_references.call_args.args[0])
    assert len(searched) == MAX_ITEMS and items[-1].id in searched and items[-2].id not in searched


def test_failure_keeps_other_results_but_job_timeout_propagates(scene, caplog):
    scene.item("termos")
    known = scene.item("kupa", prompt="cup")
    scene.v.detect.side_effect = lambda image, prompts, **kwargs: [
        Detection("desk", Box(0, 60, 200, 120, mask=np.ones((120, 200), bool)), .9), Detection("cup", Box(20, 40, 40, 80), .9)]
    scene.v.embed.side_effect = lambda crops: [[1.0] + [0.0] * 383 for _ in crops]
    scene.v.learn_references.side_effect = RuntimeError("bozuk model")
    assert [row.item_id for row in scene.run()] == [known.id] and "fotoğrafla arama tamamlanamadı" in caplog.text
    scene.v.learn_references.side_effect = JobTimeoutException("süre")
    with pytest.raises(JobTimeoutException):
        pipeline._process_photo(scene.session, scene.obs, [])


def test_mask_survives_packing(scene, monkeypatch):
    item = scene.item("termos")
    mask = np.zeros((120, 200), dtype=bool)
    mask[45:80, 92:108] = True
    scene.v.detect_references.return_value = [Detection(str(item.id), Box(90, 40, 110, 80, mask=mask), .5)]
    locate = Mock(wraps=pipeline._locate)
    monkeypatch.setattr(pipeline, "_locate", locate)
    scene.run()
    assert np.array_equal(locate.call_args.args[2].mask, mask)


def test_detect_references_keeps_every_candidate(monkeypatch):
    v = vision.Vision()
    v._detector = object()
    predict = Mock(return_value=[])
    monkeypatch.setattr(vision, "_predict_detections", predict)
    image = Image.new("RGB", SIZE)
    assert v.detect_references(image) == []
    predict.assert_called_once_with(v._detector, image, vision.PHOTO_CONF, v.s.detect_imgsz, agnostic_nms=False)


def test_video_searches_only_items_missing_from_every_frame(scene):
    known, missing = scene.item("kupa", prompt="cup"), scene.item("termos")
    scene.obs.source = ObservationSource.video
    desk = Detection("desk", Box(0, 60, 200, 120, mask=np.ones((120, 200), bool)), .9)
    frames = iter([[desk, Detection("cup", Box(20, 40, 40, 80), .9)], [desk]])
    scene.v.detect.side_effect = lambda image, prompts, **kwargs: next(frames) if "cup" in prompts else []
    scene.v.embed.side_effect = lambda crops: [[1.0] + [0.0] * 383 for _ in crops]
    scene.v.detect_references.side_effect = lambda image: [seen(missing)]
    images = [Image.new("RGB", SIZE, color) for color in ("white", "gray")]
    pipeline._process_video(scene.session, scene.obs, [], images, pipeline.datetime(2025, 1, 1))
    scene.session.commit()
    rows = {row.item_id: row for row in scene.session.query(Sighting)}
    assert rows.keys() == {known.id, missing.id} and rows[missing.id].detail["video_frames"] == 2
    scene.v.learn_references.assert_called_once()
    assert list(scene.v.learn_references.call_args.args[0]) == [missing.id]
    scene.v.unload.assert_called()

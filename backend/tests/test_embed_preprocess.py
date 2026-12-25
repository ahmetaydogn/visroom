"""DINOv2 kare dolgusu ve gömme akışı için GPU gerektirmeyen testler."""

import logging
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest
from PIL import Image

from app.config import Settings
from app.models import EMBED_DIM, Item, ItemReference
from app.spatial import Box
from app.worker import pipeline
from app.worker.vision import Detection, Vision, pad_square, select_reference_box


def test_select_reference_box_prefers_large_centered_item():
    corner = Detection("wallet", Box(0, 0, 20, 20), 0.75)
    main = Detection("wallet", Box(10, 10, 90, 90), 0.54)
    assert select_reference_box([corner, main], (100, 100)) is main.box
    assert select_reference_box([], (100, 100)) is None


@pytest.mark.parametrize("first_hit, sizes", [(True, [640]), (False, [640, 1280])])
def test_embed_reference_detection_order_and_crop(db_session, monkeypatch, first_hit, sizes):
    settings = Settings(_env_file=None, detect_imgsz=1280)
    image = Image.new("RGB", (100, 100))
    ref = ItemReference(item=Item(name="cüzdan", detector_prompt="wallet"), image_path="ref.jpg")
    db_session.add(ref)
    db_session.commit()
    hits = [Detection("wallet", Box(0, 0, 20, 20), 0.75), Detection("wallet", Box(10, 10, 90, 90), 0.54)]
    vector = [0.25] + [0.0] * (EMBED_DIM - 1)
    v = Mock()
    v.detect.side_effect = [hits] if first_hit else [[], hits]
    v.embed.return_value = [vector]
    monkeypatch.setattr(pipeline, "get_settings", lambda: settings)
    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    monkeypatch.setattr(pipeline, "gpu_lock", nullcontext)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", Mock())
    monkeypatch.setattr(pipeline, "open_image", Mock(return_value=image))
    monkeypatch.setattr(pipeline, "_vision", v)

    pipeline.embed_reference(ref.id)

    assert v.method_calls == [
        *(call.detect(image, ["wallet"], imgsz=size) for size in sizes),
        call.unload_detector(),
        call.embed([image.crop((10, 10, 90, 90))]),
        call.unload(),
    ]
    db_session.expire_all()
    saved = db_session.get(ItemReference, ref.id)
    assert saved.bbox == [10, 10, 90, 90]
    assert list(saved.embedding) == vector


def test_single_and_batch_reference_embedding_give_identical_boxes_and_vectors(db_session, tmp_path, monkeypatch):
    def normalize(features, dim):
        unit = features / np.linalg.norm(features, axis=dim, keepdims=True)
        return SimpleNamespace(cpu=lambda: unit)

    torch = Mock(inference_mode=nullcontext)
    torch.cuda.is_available.return_value = False
    torch.nn.functional.normalize = normalize
    transformers = Mock()

    def process(*, images, return_tensors):
        assert return_tensors == "pt" and len(images) == 1
        arr = np.asarray(images[0], dtype=np.float64)
        vec = np.zeros((1, EMBED_DIM), dtype=np.float64)
        vec[0, 0] = arr[..., 0].mean() + 1.0
        vec[0, 1] = arr[..., 1].mean() + 2.0
        vec[0, 2] = arr[..., 2].mean() + 3.0
        vec[0, 3] = float(images[0].width)
        return SimpleNamespace(to=lambda _device: {"pixel_values": vec})

    model = Mock()
    model.to.return_value.eval.return_value = lambda **inputs: SimpleNamespace(pooler_output=inputs["pixel_values"])
    transformers.AutoImageProcessor.from_pretrained.return_value = process
    transformers.AutoModel.from_pretrained.return_value = model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    specs = [
        ("termos", "thermos, bottle", (300, 160), (20, 40, 60), [Detection("thermos", Box(30, 20, 210, 140), 0.8)]),
        ("cüzdan", "wallet", (120, 260), (90, 10, 30), []),
        ("matara", "bottle, thermos", (240, 240), (15, 80, 140), [
            Detection("bottle", Box(0, 0, 25, 25), 0.9), Detection("bottle", Box(40, 30, 200, 210), 0.7),
        ]),
    ]
    detections = {}
    ref_ids = []
    for index, (name, prompt, size, color, dets) in enumerate(specs):
        path = tmp_path / f"ref_{index}.png"
        img = Image.new("RGB", size, color)
        img.putpixel((size[0] // 2, size[1] // 2), (250, 120, index * 40))
        img.save(path)
        detections[size] = dets
        ref = ItemReference(item=Item(name=name, detector_prompt=prompt), image_path=str(path))
        db_session.add(ref)
        db_session.flush()
        ref_ids.append(ref.id)
    db_session.commit()

    def make_vision():
        v = Vision()
        monkeypatch.setattr(v, "detect", lambda img, prompts, *, imgsz=None: detections[img.size])
        return v

    monkeypatch.setattr(pipeline, "SessionLocal", lambda: nullcontext(db_session))
    monkeypatch.setattr(pipeline, "gpu_lock", nullcontext)
    monkeypatch.setattr(pipeline, "unload_ollama_if_loaded", Mock())

    for ref_id in ref_ids:
        monkeypatch.setattr(pipeline, "_vision", make_vision())
        pipeline.embed_reference(ref_id)
    db_session.expire_all()
    single = {
        ref_id: (db_session.get(ItemReference, ref_id).bbox, list(db_session.get(ItemReference, ref_id).embedding))
        for ref_id in ref_ids
    }
    for ref_id in ref_ids:
        row = db_session.get(ItemReference, ref_id)
        row.bbox = None
        row.embedding = None
    db_session.commit()

    monkeypatch.setattr(pipeline, "_vision", make_vision())
    pipeline.embed_references(ref_ids)
    db_session.expire_all()
    batch = {
        ref_id: (db_session.get(ItemReference, ref_id).bbox, list(db_session.get(ItemReference, ref_id).embedding))
        for ref_id in ref_ids
    }
    assert batch == single


@pytest.mark.parametrize("size, offset", [((3, 9), (3, 0)), ((9, 3), (0, 3))])
def test_pad_square_preserves_ends_and_adds_gray_bands(size, offset):
    image = Image.new("RGB", size, "white")
    image.putpixel((0, 0), (255, 0, 0))
    image.putpixel((image.width - 1, image.height - 1), (0, 0, 255))
    expected = Image.new("RGB", (9, 9), (128, 128, 128))
    expected.paste(image, offset)

    assert pad_square(image) == expected


def test_pad_square_keeps_rgb_square_unchanged():
    image = Image.new("RGB", (5, 5), "red")
    assert pad_square(image) is image


@pytest.mark.parametrize("mode, size", [("RGBA", (2, 6)), ("L", (6, 6))])
def test_pad_square_converts_to_rgb(mode, size):
    result = pad_square(Image.new(mode, size))
    assert result.mode == "RGB"
    assert result.size == (6, 6)


def test_embed_empty_skips_model_loading():
    assert Vision().embed([]) == []


@pytest.fixture
def transformers(monkeypatch):
    torch = Mock(inference_mode=nullcontext)
    torch.cuda.is_available.return_value = False
    module = Mock()
    module.AutoImageProcessor.from_pretrained.return_value.return_value.to.return_value = {}
    module.pipeline.return_value.return_value = {"depth": Image.new("L", (2, 2))}
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", module)
    return module


@pytest.mark.parametrize("depth", [False, True])
@pytest.mark.parametrize("missing", [None, "processor", "model"])
def test_vision_loads_only_missing_component_online(transformers, caplog, depth, missing):
    vision = Vision()
    image = Image.new("RGB", (4, 3))
    name = vision.s.depth_model if depth else vision.s.embed_model
    processor = transformers.AutoImageProcessor.from_pretrained
    model = (transformers.AutoModelForDepthEstimation if depth else transformers.AutoModel).from_pretrained
    if missing == "processor":
        # Gerçek metin: önbellekten söz etmez, eski metin denetimi bunu kaçırıp temiz kurulumu durduruyordu.
        error = OSError(f"Can't load image processor for '{name}'.")
        processor.side_effect = [error, processor.return_value]
    if missing == "model":
        model.side_effect = [OSError("Couldn't find them in the cached files"), model.return_value]
    with caplog.at_level(logging.INFO, logger="visroom.worker.vision"):
        for _ in range(2):
            if depth:
                assert vision.depth_map(image).shape == (3, 4)
            else:
                vision.embed([image])
    local, download = call(name, local_files_only=True), call(name, local_files_only=False)
    assert processor.call_args_list == ([local, download] if missing == "processor" else [local])
    assert model.call_args_list == ([local, download] if missing == "model" else [local])
    assert caplog.text.count("indiriliyor") == int(missing is not None)
    if depth:
        transformers.pipeline.assert_called_once_with(
            "depth-estimation", model=model.return_value, image_processor=processor.return_value, device=-1,
        )


@pytest.mark.parametrize("error", [
    RuntimeError("CUDA out of memory"), PermissionError("okunamadı"), ValueError("geçersiz model"),
])
def test_vision_does_not_download_on_unrelated_errors(transformers, error):
    model = transformers.AutoModelForDepthEstimation.from_pretrained
    model.side_effect = error
    vision = Vision()
    with pytest.raises(type(error), match=str(error)):
        vision.depth_map(Image.new("RGB", (2, 2)))
    model.assert_called_once_with(vision.s.depth_model, local_files_only=True)
    transformers.pipeline.assert_not_called()


def test_embed_pads_before_processing_and_normalizes_each_vector(monkeypatch):
    def normalize(features, dim):
        unit = features / np.linalg.norm(features, axis=dim, keepdims=True)
        return SimpleNamespace(cpu=lambda: unit)

    torch = Mock(inference_mode=nullcontext)
    torch.nn.functional.normalize = normalize
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", Mock())

    proc = Mock()
    proc.return_value.to.return_value = {}
    model = Mock()
    model.return_value.pooler_output = np.array([[3.0, 4.0], [0.0, -2.0]])
    vision = Vision()
    vision._embedder = (proc, model, "cpu")
    crops = [Image.new("RGB", (3, 9), "red"), Image.new("RGB", (6, 2), "blue")]

    embeddings = vision.embed(crops)

    proc.assert_called_once_with(images=[pad_square(c) for c in crops], return_tensors="pt")
    np.testing.assert_allclose(embeddings, [[0.6, 0.8], [0.0, -1.0]])

"""DINOv2 kare dolgusu ve gömme akışı için GPU gerektirmeyen testler."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from app.worker.vision import Vision, pad_square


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

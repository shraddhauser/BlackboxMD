import io

import pytest
import torch
from PIL import Image

from xai.xai_engine import preprocess_image

SHAPE = (1, 3, 256, 256)


def test_accepts_bytes(tiny_png_bytes):
    image, tensor = preprocess_image(tiny_png_bytes)
    assert image.size == (32, 24)
    assert tuple(tensor.shape) == SHAPE


@pytest.mark.parametrize("as_type", [str, lambda p: p], ids=["str", "Path"])
def test_accepts_path(sample_image_path, as_type):
    _, tensor = preprocess_image(as_type(sample_image_path))
    assert tuple(tensor.shape) == SHAPE
    assert torch.isfinite(tensor).all()


@pytest.mark.parametrize("bad", [123, None, ["a.png"]])
def test_unsupported_type_raises(bad):
    with pytest.raises(ValueError):
        preprocess_image(bad)


@pytest.mark.parametrize("mode", ["L", "RGBA"])
def test_converted_to_three_channels(mode):
    buf = io.BytesIO()
    Image.new(mode, (40, 40)).save(buf, "PNG")
    image, tensor = preprocess_image(buf.getvalue())
    assert image.mode == "RGB"
    assert tuple(tensor.shape) == SHAPE


def test_imagenet_normalisation():
    _, tensor = preprocess_image(Image.new("RGB", (256, 256), (255, 255, 255)))
    expected = [(1 - m) / s for m, s in zip([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
    assert tensor[0, :, 0, 0].tolist() == pytest.approx(expected, abs=1e-5)

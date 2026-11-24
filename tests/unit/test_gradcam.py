import base64
import io

import numpy as np
import pytest
from PIL import Image

from xai import xai_engine

TARGET = 1  # for this random model, class 0 gives an all-zero heatmap


def decode(data_uri):
    return Image.open(io.BytesIO(base64.b64decode(data_uri.split(",", 1)[1])))


@pytest.fixture
def result(random_model, sample_image_path, monkeypatch):
    """run_gradcam() output, plus the raw heatmap it passed to the overlay renderer."""
    seen = {}
    render = xai_engine.heatmap_to_overlay

    def spy(image, heatmap, *args, **kwargs):
        seen["heatmap"] = np.array(heatmap)
        return render(image, heatmap, *args, **kwargs)

    monkeypatch.setattr(xai_engine, "heatmap_to_overlay", spy)
    image, tensor = xai_engine.preprocess_image(sample_image_path)
    out = xai_engine.run_gradcam(random_model, tensor, TARGET, image)
    return {"out": out, "heatmap": seen["heatmap"], "image": image, "tensor": tensor}


def test_heatmap_size_and_range(result):
    heatmap = result["heatmap"]
    assert heatmap.shape == tuple(result["tensor"].shape[-2:]) == (256, 256)
    assert np.isfinite(heatmap).all()
    assert heatmap.min() == 0 and heatmap.max() == pytest.approx(1)
    assert result["out"]["max_activation"] == pytest.approx(heatmap.max())
    assert result["out"]["features"]["location"].startswith("image ")


def test_overlay_shape_equals_input_shape(result):
    overlay = decode(result["out"]["overlay_base64"])
    assert overlay.size == result["image"].size
    assert np.asarray(overlay).shape == np.asarray(result["image"]).shape


@pytest.mark.parametrize("size", [(300, 120), (97, 211), (256, 256), (1, 1)])
def test_overlay_and_heatmap_take_the_original_size(size):
    heatmap = np.zeros((256, 256), np.float32)
    heatmap[:64, :64] = 1.0
    image = Image.new("RGB", size, (80, 80, 80))
    assert decode(xai_engine.heatmap_to_overlay(image, heatmap)).size == size
    assert xai_engine.resize_heatmap(heatmap, size).shape == (size[1], size[0])


def test_overlay_shows_the_hot_spot_where_it_is():
    heatmap = np.zeros((256, 256), np.float32)
    heatmap[:60, 196:] = 1.0  # top right
    overlay = np.asarray(decode(xai_engine.heatmap_to_overlay(Image.new("RGB", (400, 200), (80, 80, 80)), heatmap)))
    red_minus_blue = overlay[..., 0].astype(int) - overlay[..., 2]
    hot = np.unravel_index(red_minus_blue.argmax(), red_minus_blue.shape)
    assert hot[0] < 100 and hot[1] > 200
    assert red_minus_blue[150, 50] < 0  # no attention is blue


def test_empty_heatmap_has_no_features(random_model, sample_image_path):
    image, tensor = xai_engine.preprocess_image(sample_image_path)
    assert xai_engine.run_gradcam(random_model, tensor, 0, image)["features"] is None


def test_hooks_are_removed(random_model, sample_image_path):
    image, tensor = xai_engine.preprocess_image(sample_image_path)
    xai_engine.run_gradcam(random_model, tensor, TARGET, image)
    layer = random_model.features.denseblock4
    assert not layer._forward_hooks and not layer._backward_hooks

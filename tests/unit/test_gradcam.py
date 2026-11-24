import base64
import io

import numpy as np
import pytest
from PIL import Image

from xai import xai_engine

TARGET = 1  # for this random model, class 0 gives an all-zero heatmap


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
    overlay = Image.open(io.BytesIO(base64.b64decode(out["overlay_base64"].split(",", 1)[1])))
    return {"out": out, "heatmap": seen["heatmap"], "overlay": overlay, "tensor": tensor}


def test_heatmap_size_and_range(result):
    heatmap = result["heatmap"]
    assert heatmap.shape == tuple(result["tensor"].shape[-2:]) == (256, 256)
    assert np.isfinite(heatmap).all()
    assert heatmap.min() == 0 and heatmap.max() == pytest.approx(1)
    assert result["out"]["max_activation"] == pytest.approx(heatmap.max())
    assert result["out"]["features"]["location"]


@pytest.mark.xfail(strict=True, reason="overlay is rendered at 400x400; size decision pending")
def test_overlay_is_input_size(result):
    assert result["overlay"].size == (256, 256)


def test_hooks_are_removed(random_model, sample_image_path):
    image, tensor = xai_engine.preprocess_image(sample_image_path)
    xai_engine.run_gradcam(random_model, tensor, TARGET, image)
    layer = random_model.features.denseblock4
    assert not layer._forward_hooks and not layer._backward_hooks

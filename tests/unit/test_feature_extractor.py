import numpy as np
import pytest
from PIL import Image

from xai.feature_extractor import calculate_activation_concentration, extract_heatmap_features, segment_lung_mask


def blob(cy, cx, sigma=15):
    y, x = np.ogrid[:256, :256]
    return np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2))


# Radiological convention: the right side of the image is the patient's left lung.
@pytest.mark.parametrize("cy, cx, words", [
    (75, 180, ("upper", "left")),
    (75, 75, ("upper", "right")),
    (180, 180, ("lower", "left")),
    (180, 75, ("lower", "right")),
])
def test_hot_spot_location(cy, cx, words):
    features = extract_heatmap_features(blob(cy, cx))
    assert all(w in features["location"].lower() for w in words)
    assert features["center_of_mass"]["y"] == pytest.approx(cy, abs=8)
    assert features["center_of_mass"]["x"] == pytest.approx(cx, abs=8)


def test_concentrated_blob_ranks_above_noise():
    focal_label, focal = calculate_activation_concentration(blob(128, 128) > 0.4, 128, 128)
    noise = np.random.default_rng(0).random((256, 256)) > 0.5
    diffuse_label, diffuse = calculate_activation_concentration(noise, 128, 128)
    assert focal < diffuse  # the score is dispersion: lower means more concentrated
    assert focal_label == "High (Focal)"
    assert diffuse_label == "Low (Diffuse)"


def test_empty_mask_is_diffuse():
    assert calculate_activation_concentration(np.zeros((256, 256), bool), 0, 0) == ("Low (Diffuse)", 0.0)


@pytest.mark.parametrize("size", [(256, 256), (128, 200)])
@pytest.mark.parametrize("image", [None, Image.new("RGB", (300, 220), (60, 60, 60))], ids=["no-image", "image"])
def test_lung_mask_size(size, image):
    mask, pixels = segment_lung_mask(image, target_size=size)
    assert mask.shape == size
    assert mask.dtype == bool
    assert pixels == mask.sum() > 0


def test_flat_heatmap_does_not_crash():
    assert extract_heatmap_features(np.zeros((256, 256)))["activated_pixels"] == 0


def test_wrong_shape_raises():
    with pytest.raises(ValueError):
        extract_heatmap_features(np.zeros((2, 3, 4)))

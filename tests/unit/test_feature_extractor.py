import numpy as np
import pytest
from PIL import Image
from report_checks import all_text, assert_no_anatomy

from xai.feature_extractor import (calculate_activation_concentration, describe_image_location,
                                   extract_heatmap_features, segment_lung_mask)


def blob(cy, cx, sigma=15):
    y, x = np.ogrid[:256, :256]
    return np.exp(-((y - cy) ** 2 + (x - cx) ** 2) / (2 * sigma ** 2))


# Image coordinates: "left" is the left of the image as displayed, not a patient side.
@pytest.mark.parametrize("cy, cx, quadrant", [
    (50, 50, "top-left"),
    (50, 200, "top-right"),
    (200, 50, "bottom-left"),
    (200, 200, "bottom-right"),
])
def test_hot_spot_location(cy, cx, quadrant):
    features = extract_heatmap_features(blob(cy, cx))
    assert features["location"] == f"image {quadrant} quadrant"
    assert features["center_of_mass"]["y"] == pytest.approx(cy, abs=2)
    assert features["center_of_mass"]["x"] == pytest.approx(cx, abs=2)
    assert_no_anatomy(all_text(features))


@pytest.mark.parametrize("cy, cx, location", [
    (128, 128, "image center"),
    (50, 135, "image top"),
    (200, 120, "image bottom"),
    (135, 50, "image left"),
    (120, 200, "image right"),
])
def test_near_a_middle_line_no_side_is_claimed(cy, cx, location):
    assert extract_heatmap_features(blob(cy, cx))["location"] == location


@pytest.mark.parametrize("cy, cx, h, w, quadrant", [(10, 290, 100, 300, "top-right"), (90, 10, 100, 300, "bottom-left")])
def test_location_uses_relative_position(cy, cx, h, w, quadrant):
    assert describe_image_location(cy, cx, h, w)["location"] == f"image {quadrant} quadrant"


def test_attention_outside_the_lungs_is_reported_where_it_is():
    """Attention in an image corner must not be moved or hidden."""
    features = extract_heatmap_features(blob(5, 5, sigma=4))
    assert features["location"] == "image top-left quadrant"


@pytest.mark.parametrize("share", [0.001, 0.25, 0.9])
def test_area_is_not_clamped(share):
    heatmap = np.zeros((256, 256))
    heatmap.flat[:int(heatmap.size * share)] = 1.0
    features = extract_heatmap_features(heatmap)
    assert features["attention_area_pct"] == pytest.approx(share * 100, abs=0.1)
    assert features["attention_area_str"] == f"{features['attention_area_pct']:.1f}% of the image"


def test_strength_is_not_reported():
    """Maps are scaled to a peak of 1, so a strength would be the same for every image."""
    assert not [k for k in extract_heatmap_features(blob(50, 50)) if "intensity" in k or "level" in k]


def test_concentrated_blob_ranks_above_noise():
    focal_label, focal = calculate_activation_concentration(blob(128, 128) > 0.4, 128, 128)
    noise = np.random.default_rng(0).random((256, 256)) > 0.5
    diffuse_label, diffuse = calculate_activation_concentration(noise, 128, 128)
    assert focal < diffuse  # the score is dispersion: lower means more concentrated
    assert focal_label == "Concentrated"
    assert diffuse_label == "Spread out"


def test_empty_mask():
    assert calculate_activation_concentration(np.zeros((256, 256), bool), 0, 0) == ("Spread out", 0.0)


@pytest.mark.parametrize("value", [0.0, 0.7])
def test_flat_heatmap_has_no_features(value):
    assert extract_heatmap_features(np.full((256, 256), value)) is None


def test_wrong_shape_raises():
    with pytest.raises(ValueError):
        extract_heatmap_features(np.zeros((2, 3, 4)))


@pytest.mark.parametrize("size", [(256, 256), (128, 200)])
@pytest.mark.parametrize("image", [None, Image.new("RGB", (300, 220), (60, 60, 60))], ids=["no-image", "image"])
def test_lung_mask_size(size, image):
    mask, pixels = segment_lung_mask(image, target_size=size)
    assert mask.shape == size
    assert mask.dtype == bool
    assert pixels == mask.sum() > 0

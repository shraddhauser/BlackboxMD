import json
import math

import pytest

from xai.xai_engine import DEFAULT_CLASSES, get_temperature, predict, preprocess_image


@pytest.fixture
def tensor(tiny_png_bytes):
    return preprocess_image(tiny_png_bytes)[1]


def test_valid_probabilities(random_model, tensor):
    index, confidence, probs = predict(random_model, tensor, DEFAULT_CLASSES, temperature=1.0)
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-5)
    assert len(probs) == 4
    assert confidence == max(probs.values())
    assert 0 <= index < 4
    assert probs[DEFAULT_CLASSES[index]] == confidence


def test_higher_temperature_is_flatter(random_model, tensor):
    entropies = []
    for t in (0.1, 1.0, 5.0):
        probs = predict(random_model, tensor, DEFAULT_CLASSES, temperature=t)[2].values()
        entropies.append(-sum(p * math.log(p) for p in probs if p > 0))
    assert entropies[0] < entropies[1] < entropies[2]


def test_temperature_does_not_change_the_class(random_model, tensor):
    assert len({predict(random_model, tensor, DEFAULT_CLASSES, temperature=t)[0] for t in (0.1, 1.0, 5.0)}) == 1


@pytest.mark.parametrize("content, expected", [
    ({"checkpoint": "m.pth", "temperature": 1.7}, 1.7),
    ({"checkpoint": "other.pth", "temperature": 1.7}, 1.0),  # fitted for a different model
    ({"checkpoint": "m.pth", "temperature": -1}, 1.0),
    ({"checkpoint": "m.pth"}, 1.0),
    ("not json", 1.0),
    (None, 1.0),  # no file
])
def test_get_temperature(tmp_path, content, expected):
    path = tmp_path / "calibration.json"
    if content is not None:
        path.write_text(content if isinstance(content, str) else json.dumps(content))
    assert get_temperature(path, "models/m.pth") == expected

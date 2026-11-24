"""split_v2.csv: byte-identical images never cross splits. (Near-duplicates do, see test_group_integrity.py.)"""

import csv
from collections import Counter
from pathlib import Path

import pytest

SPLIT = Path(__file__).resolve().parents[2] / "data_splits" / "split_v2.csv"
LABELS = {"adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"}


@pytest.fixture(scope="module")
def rows():
    with open(SPLIT, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_no_md5_in_two_splits(rows):
    splits = {}
    for r in rows:
        splits.setdefault(r["md5"], set()).add(r["split"])
    assert {m: s for m, s in splits.items() if len(s) > 1} == {}


def test_each_md5_and_path_appears_once(rows):
    assert len({r["md5"] for r in rows}) == len({r["filepath"] for r in rows}) == len(rows)


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_all_labels_in_every_split(rows, split):
    assert {r["label"] for r in rows if r["split"] == split} == LABELS


@pytest.mark.parametrize("split, share", [("train", 0.70), ("val", 0.15), ("test", 0.15)])
def test_split_ratio(rows, split, share):
    assert Counter(r["split"] for r in rows)[split] / len(rows) == pytest.approx(share, abs=0.03)

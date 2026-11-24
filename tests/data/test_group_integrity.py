"""No near-duplicate group may sit on both sides of a cross-validation split."""

import csv
from collections import defaultdict
from pathlib import Path

import pytest

SPLITS = Path(__file__).resolve().parents[2] / "data_splits"
FOLD_COLUMNS = [f"fold_{k}" for k in range(5)]
LABELS = {"adenocarcinoma", "large.cell.carcinoma", "normal", "squamous.cell.carcinoma"}
TWO_LABEL_MD5 = "acd405d5bb971e46887c9ebc14e2f48f"  # excluded on purpose, see docs/DATASET.md


def read(name):
    with open(SPLITS / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module")
def folds():
    return read("folds_v3.csv")


def test_folds_match_groups_file(folds):
    keys = ("filepath", "md5", "label", "group_id")
    assert {tuple(r[k] for k in keys) for r in folds} == {tuple(r[k] for k in keys) for r in read("groups_v3.csv")}


def test_no_group_is_held_out_in_two_folds(folds):
    held_out_in = defaultdict(set)
    for r in folds:
        held_out_in[r["group_id"]].update(c for c in FOLD_COLUMNS if r[c] == "test")
    assert {g: f for g, f in held_out_in.items() if len(f) != 1} == {}


@pytest.mark.parametrize("column", FOLD_COLUMNS)
def test_no_group_crosses_train_val_test(folds, column):
    roles = defaultdict(set)
    for r in folds:
        roles[r["group_id"]].add(r[column])
    assert {g: x for g, x in roles.items() if len(x) > 1} == {}


def test_every_image_is_held_out_exactly_once(folds):
    assert all([r[c] for c in FOLD_COLUMNS].count("test") == 1 for r in folds)


@pytest.mark.parametrize("column", FOLD_COLUMNS)
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_all_labels_in_every_split(folds, column, split):
    assert {r["label"] for r in folds if r[column] == split} == LABELS


def test_each_md5_appears_once_and_two_label_image_is_excluded(folds):
    md5s = [r["md5"] for r in folds]
    assert len(md5s) == len(set(md5s))
    assert TWO_LABEL_MD5 not in md5s


def test_v2_split_is_not_group_safe():
    """Documents why v2's test accuracy is optimistic; the number is quoted in the README."""
    group = {r["filepath"]: r["group_id"] for r in read("groups_v3.csv")}
    split = read("split_v2.csv")
    train_groups = {group[r["filepath"]] for r in split if r["split"] == "train"}
    test = [r for r in split if r["split"] == "test"]
    assert (sum(group[r["filepath"]] in train_groups for r in test), len(test)) == (98, 127)

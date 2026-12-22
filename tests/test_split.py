"""Checks that the committed train/val/test split has no leakage."""
from pathlib import Path

import pandas as pd
import pytest

SPLIT_FILE = Path(__file__).resolve().parents[1] / "data" / "splits" / "split_v1.csv"
CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]  # label 0..6
SPLITS = {"train", "val", "test"}


@pytest.fixture(scope="module")
def split():
    """Load the saved split once for all tests."""
    return pd.read_csv(SPLIT_FILE)


def test_every_image_appears_once(split):
    """All 10,015 images are present, with no repeats."""
    assert len(split) == 10015
    assert split["image_id"].is_unique


@pytest.mark.parametrize("column", ["lesion_id", "group_id"])
def test_no_lesion_or_group_in_two_splits(split, column):
    """Photos of one lesion (or one group) stay in one split."""
    assert split.groupby(column)["split"].nunique().max() == 1


def test_every_class_in_every_split(split):
    """Train, val and test each contain all seven classes."""
    assert set(split["split"]) == SPLITS
    for name, part in split.groupby("split"):
        assert set(part["dx"]) == set(CLASSES), name


def test_labels_match_class_names(split):
    """The integer label follows the alphabetical class order."""
    assert (split["label"] == split["dx"].map(CLASSES.index)).all()

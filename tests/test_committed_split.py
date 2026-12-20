"""Checks on the split files in the repo. They need no images, so they run in CI."""

import pandas as pd
import pytest

from lesionlab.cli import PAIRS_FILE, SPLIT_FILE
from lesionlab.config import N_FOLDS
from lesionlab.data.duplicates import SAME_LESION


@pytest.fixture(scope="module")
def split():
    return pd.read_csv(SPLIT_FILE)


@pytest.fixture(scope="module")
def pairs():
    return pd.read_csv(PAIRS_FILE)


def test_every_image_has_one_fold(split):
    assert len(split) == split["image_id"].nunique() == 10015
    assert split["lesion_id"].nunique() == 7470
    assert set(split["fold"]) == set(range(N_FOLDS))


@pytest.mark.parametrize("column", ["lesion_id", "scored_as", "group_id"])
def test_no_lesion_is_in_two_folds(split, column):
    assert (split.groupby(column)["fold"].nunique() == 1).all()


def test_hidden_duplicates_share_a_fold(split, pairs):
    fold = split.set_index("image_id")["fold"]
    inside = pairs.dropna(subset=["lesion_b"])
    assert len(inside) > 0
    assert (inside["image_a"].map(fold) == inside["image_b"].map(fold)).all()


def test_folds_are_about_the_same_size(split):
    lesions = split.groupby("fold")["scored_as"].nunique()
    assert lesions.max() - lesions.min() < 0.02 * lesions.mean()


def test_only_clear_matches_are_scored_as_one(split, pairs):
    first = split.drop_duplicates("lesion_id").set_index("lesion_id")["scored_as"]
    joined = first[first.index != first]
    clear = pairs[pairs["points"] >= SAME_LESION]
    assert set(joined.index) <= set(clear["lesion_a"]) | set(clear["lesion_b"])

import numpy as np
import pandas as pd
import pytest

from lesionlab.config import CLASSES, N_FOLDS
from lesionlab.data.metadata import MetadataError, validate
from lesionlab.data.splits import LeakageError, assert_disjoint, assign_folds, fold_indices


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    """Made-up lesions with 1-4 photos each and HAM10000-like imbalance."""
    rng = np.random.default_rng(0)
    rows = []
    sizes = {"akiec": 40, "bcc": 60, "bkl": 120, "df": 40, "mel": 100, "nv": 700, "vasc": 40}
    for dx, n in sizes.items():
        for i in range(n):
            for j in range(rng.integers(1, 5)):
                rows.append((f"{dx}{i}", f"{dx}{i}_{j}", dx))
    df = pd.DataFrame(rows, columns=["lesion_id", "image_id", "dx"])
    df["label"] = df["dx"].map({c: i for i, c in enumerate(CLASSES)})
    df["group_id"] = df["lesion_id"]
    df = df.sample(frac=1, random_state=1, ignore_index=True)
    df["fold"] = assign_folds(df)
    return df


def test_no_lesion_crosses_outer_folds(frame):
    assert (frame.groupby("lesion_id")["fold"].nunique() == 1).all()


@pytest.mark.parametrize("k", range(N_FOLDS))
def test_train_val_test_share_no_lesion_and_cover_everything(frame, k):
    f = fold_indices(frame, k)
    parts = [set(frame["lesion_id"].iloc[i]) for i in (f.train, f.val, f.test)]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert sorted(np.concatenate([f.train, f.val, f.test])) == list(range(len(frame)))


def test_every_class_is_in_every_part(frame):
    for k in range(N_FOLDS):
        f = fold_indices(frame, k)
        for part in (f.train, f.val, f.test):
            assert set(frame["dx"].iloc[part]) == set(CLASSES)


def test_splitting_by_image_is_caught_as_leakage(frame):
    """The mistake this project exists to avoid must fail loudly."""
    order = np.random.default_rng(0).permutation(len(frame))
    with pytest.raises(LeakageError):
        assert_disjoint(frame["lesion_id"], train=order[:800], test=order[800:])


def test_near_duplicate_lesions_stay_together(frame):
    """Two lesion IDs that share a group must land in the same fold."""
    df = frame.drop(columns="fold").copy()
    df.loc[df["lesion_id"].isin(["nv1", "nv2"]), "group_id"] = "nv1"
    df["fold"] = assign_folds(df)
    assert df.loc[df["lesion_id"].isin(["nv1", "nv2"]), "fold"].nunique() == 1


def test_splits_are_reproducible(frame):
    pd.testing.assert_series_equal(assign_folds(frame), frame["fold"])


def test_bad_fold_number_is_rejected(frame):
    with pytest.raises(ValueError, match="fold must be"):
        fold_indices(frame, N_FOLDS)


def _valid() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "lesion_id": ["a", "a", "b"],
            "image_id": ["1", "2", "3"],
            "dx": ["mel", "mel", "nv"],
            "dx_type": "histo",
            "age": 50.0,
            "sex": "male",
            "localization": "back",
            "dataset": "x",
        }
    )


@pytest.mark.parametrize(
    ("column", "values", "message"),
    [
        ("image_id", ["1", "1", "3"], "not unique"),
        ("dx", ["mel", "nv", "nv"], "more than one diagnosis"),
        ("dx", ["mel", "mel", "wart"], "unknown diagnoses"),
        ("lesion_id", ["a", None, "b"], "empty values"),
    ],
)
def test_metadata_problems_are_rejected(column, values, message):
    df = _valid()
    validate(df)
    df[column] = values
    with pytest.raises(MetadataError, match=message):
        validate(df)

import cv2
import numpy as np
import pandas as pd
import pytest

from lesionlab.data.duplicates import (
    add_groups,
    all_features,
    find_pairs,
    hidden_pairs,
    matching_points,
    merge_groups,
)
from lesionlab.data.images import HEIGHT, WIDTH


def _photo(seed: int) -> np.ndarray:
    """A made-up skin texture: smooth noise with a dark patch."""
    rng = np.random.default_rng(seed)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (HEIGHT, WIDTH)).astype(np.float32), (0, 0), 2.5)
    grey = 150 + 45 * noise / noise.std()
    cv2.circle(grey, (170, 128), 50, 70, -1)
    return np.clip(np.stack([grey, grey * 0.8, grey * 0.7], -1), 0, 255).astype(np.uint8)


def _rephotograph(photo: np.ndarray) -> np.ndarray:
    """The same spot again: turned, zoomed, shifted and in other light."""
    move = cv2.getRotationMatrix2D((WIDTH / 2, HEIGHT / 2), 35, 1.2)
    move[:, 2] += (12, -8)
    turned = cv2.warpAffine(photo, move, (WIDTH, HEIGHT), borderMode=cv2.BORDER_REFLECT)
    return np.clip(turned * np.array([0.8, 0.9, 1.1]) + 10, 0, 255).astype(np.uint8)


@pytest.fixture(scope="module")
def feats():
    photos = [_photo(s) for s in range(12)]
    return all_features([*photos, _rephotograph(photos[3]), _rephotograph(photos[7])])


def test_second_photos_of_the_same_spot_are_found(feats):
    pairs = find_pairs(feats, per_image=5)
    found = {(int(r.a), int(r.b)) for r in pairs.itertuples() if r.points >= 10}
    assert found == {(3, 12), (7, 13)}


def test_an_image_is_never_paired_with_itself(feats):
    pairs = find_pairs(feats, per_image=5)
    assert (pairs["a"] < pairs["b"]).all()


def test_a_blank_photo_matches_nothing(feats):
    blank = all_features([np.full((HEIGHT, WIDTH, 3), 128, np.uint8)])[0]
    assert matching_points(blank, feats[0]) == 0


def test_chains_of_duplicates_become_one_group():
    groups = merge_groups(["L1", "L2", "L3", "L4"], [("L3", "L2"), ("L1", "L3")])
    assert groups == {"L1": "L1", "L2": "L1", "L3": "L1", "L4": "L4"}


def test_only_pairs_the_dataset_does_not_know_about_are_listed():
    lesion = pd.Series({"i0": "L1", "i1": "L1", "i2": "L2"})
    pairs = pd.DataFrame(
        {"a": [0, 0, 1, 3, 1], "b": [1, 2, 3, 4, 2], "points": [99, 30, 12, 50, 7]}
    )
    out = hidden_pairs(pairs, ["i0", "i1", "i2", "t3", "t4"], lesion)
    # Known repeat photos, test-test pairs and weak matches are left out.
    assert out[["image_a", "image_b"]].to_numpy().tolist() == [["i0", "i2"], ["i1", "t3"]]
    assert out["lesion_b"].isna().tolist() == [False, True]


def test_unsure_pairs_share_a_fold_but_are_scored_apart():
    meta = pd.DataFrame({"lesion_id": list("ABCDEF"), "label": [5, 5, 5, 5, 4, 5]})
    pairs = pd.DataFrame(
        {
            "lesion_a": ["A", "C", "E", "A"],
            "lesion_b": ["B", "D", "F", None],
            "points": [10, 9, 80, 80],  # sure, unsure, sure but different diagnoses, test photo
        }
    )
    out = add_groups(meta, pairs)
    assert out["group_id"].tolist() == ["A", "A", "C", "C", "E", "E"]
    assert out["scored_as"].tolist() == ["A", "A", "C", "D", "E", "F"]

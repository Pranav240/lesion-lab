import numpy as np
import pandas as pd
import pytest

from lesionlab.config import CLASSES, MEL
from lesionlab.evaluate.analysis import Scored
from lesionlab.evaluate.explain import EDGE_AREA, GROUPS, edge_share, group_of, pick, summarise


def scored(labels, flagged) -> Scored:
    n = len(labels)
    lesions = pd.DataFrame(
        {
            "lesion_id": [f"L{i:03d}" for i in range(n)],
            "label": labels,
            "dataset": "rosendahl",
            "flagged": np.array(flagged, bool),
        }
    )
    blank = np.zeros((n, len(CLASSES)))
    return Scored("resnet18_imagenet", lesions, blank, blank, np.zeros(n, int))


def test_groups_by_hand():
    got = group_of(scored([MEL, MEL, 0, 0], [True, False, True, False]))
    assert [GROUPS[g] for g in got] == list(GROUPS)


def test_pick_is_repeatable_balanced_and_never_repeats_a_lesion():
    s = scored([MEL] * 20 + [5] * 80, ([True] * 10 + [False] * 10) + ([True] * 10 + [False] * 70))
    a, b = pick(s, 6, seed=1), pick(s, 6, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert a["group"].value_counts().to_dict() == dict.fromkeys(GROUPS, 6)
    assert a["lesion_id"].is_unique
    assert not a["lesion_id"].equals(pick(s, 6, seed=2)["lesion_id"])


def test_edge_share_by_hand():
    cam = np.ones((224, 224))
    assert edge_share(cam) == pytest.approx(EDGE_AREA) == pytest.approx(24 / 49)
    middle = np.zeros((224, 224))
    middle[100:120, 100:120] = 1
    assert edge_share(middle) == 0
    corner = np.zeros((224, 224))
    corner[:10, :10] = 1
    assert edge_share(corner) == 1
    assert np.isnan(edge_share(np.zeros((224, 224))))


def test_summary_counts_photos_without_any_heat():
    rows = pd.DataFrame({"group": ["a"] * 3 + ["b"], "edge_share": [0.2, 0.6, np.nan, 0.1]})
    table = summarise(rows).set_index("group")
    assert table.loc["a", "lesions"] == 3 and table.loc["a", "no_heat"] == 1
    assert table.loc["a", "median_edge_share"] == pytest.approx(0.4)

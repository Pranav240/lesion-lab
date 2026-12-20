"""Lesion-grouped cross-validation splits.

The same lesion is often photographed several times, so splitting by image would put near-copies
of a training image into the test fold. Every split here is made on groups of lesions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from lesionlab.config import INNER_SPLITS, N_FOLDS, SEED


class LeakageError(AssertionError):
    """The same lesion group appears on both sides of a split."""


@dataclass(frozen=True)
class FoldIndices:
    """Row positions into the metadata frame."""

    train: np.ndarray
    val: np.ndarray  # inner validation: early stopping, temperature, threshold
    test: np.ndarray  # outer fold: scored once by the model trained without it


def assert_disjoint(groups: pd.Series, **parts: np.ndarray) -> None:
    names = list(parts)
    sets = {n: set(groups.iloc[parts[n]]) for n in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            shared = sets[a] & sets[b]
            if shared:
                raise LeakageError(f"{len(shared)} lesion groups in both {a} and {b}")


def assign_folds(df: pd.DataFrame, group_col: str = "group_id") -> pd.Series:
    """Return the outer fold number (0..4) of every image."""
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold = np.full(len(df), -1)
    for k, (_, test) in enumerate(splitter.split(df, df["label"], df[group_col])):
        fold[test] = k
    if (fold < 0).any():
        raise AssertionError("some images were not assigned to a fold")
    return pd.Series(fold, index=df.index, name="fold")


def add_inner_validation(df: pd.DataFrame, saved: pd.DataFrame) -> pd.DataFrame:
    """Add one true/false column per outer fold, marking the photos the published runs tuned on.

    scikit-learn 1.8 changed how StratifiedGroupKFold shuffles, so the same seed no longer gives the
    same inner split. Reading it from a file keeps later runs comparable with the published one.
    """
    unknown = set(saved["image_id"]) - set(df["image_id"])
    if unknown:
        raise ValueError(f"{len(unknown)} saved validation photos are not in the metadata")
    out = df.copy()
    for k in range(N_FOLDS):
        out[f"val{k}"] = out["image_id"].isin(saved.loc[saved["fold"] == k, "image_id"])
    return out


def fold_indices(df: pd.DataFrame, k: int, group_col: str = "group_id") -> FoldIndices:
    """Train, inner-validation and outer-test rows for outer fold ``k``."""
    if not 0 <= k < N_FOLDS:
        raise ValueError(f"fold must be 0..{N_FOLDS - 1}")
    test = np.flatnonzero(df["fold"].to_numpy() == k)
    rest = np.flatnonzero(df["fold"].to_numpy() != k)
    if f"val{k}" in df:  # the saved split, see add_inner_validation
        chosen = df[f"val{k}"].to_numpy(dtype=bool)
        out = FoldIndices(train=rest[~chosen[rest]], val=np.flatnonzero(chosen), test=test)
    else:
        inner = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED + 1 + k)
        part = df.iloc[rest]
        tr, va = next(inner.split(part, part["label"], part[group_col]))
        out = FoldIndices(train=rest[tr], val=rest[va], test=test)
    assert_disjoint(df[group_col], train=out.train, val=out.val, test=out.test)
    assert_disjoint(df["lesion_id"], train=out.train, val=out.val, test=out.test)
    return out

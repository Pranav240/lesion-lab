"""Which lesions arrive when, including the two batches that are spoiled on purpose."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from lesionlab.config import CLASSES

SEED = 20261219
TRAIN_FOLDS, GATE_FOLD, FINAL_FOLD = (0, 1, 2), 3, 4
N_START, N_BATCHES = 1000, 6
N_REPEATED = 50
SHUFFLED = 0.60


@dataclass(frozen=True)
class Batch:
    batch_id: str
    lesions: pd.DataFrame  # lesion_id and label, as delivered


def schedule(lesions: pd.DataFrame, n_start: int = N_START) -> list[Batch]:
    """``lesions`` has one row per lesion: lesion_id, label (a class name) and fold."""
    rng = np.random.default_rng(SEED)
    pool = lesions[lesions["fold"].isin(TRAIN_FOLDS)].sort_values("lesion_id")
    pool = pool[["lesion_id", "label"]].iloc[rng.permutation(len(pool))]
    start, rest = pool.iloc[:n_start], pool.iloc[n_start:]
    good = [rest.iloc[i] for i in np.array_split(np.arange(len(rest)), N_BATCHES)]

    # Batch 3 with some of its lesions swapped for ones that arrived at the start.
    repeated = pd.concat([good[2].iloc[N_REPEATED:], start.iloc[:N_REPEATED]])

    # Batch 5 with the labels of 60% of its lesions passed around among them.
    shuffled = good[4].copy()
    rows = rng.choice(len(shuffled), round(SHUFFLED * len(shuffled)), replace=False)
    labels = shuffled["label"].to_numpy(copy=True)
    labels[rows] = labels[rng.permutation(rows)]
    shuffled["label"] = labels

    named = [
        ("start", start),
        ("batch-1", good[0]),
        ("batch-2", good[1]),
        ("spoiled-repeats", repeated),
        ("batch-3", good[2]),
        ("batch-4", good[3]),
        ("spoiled-labels", shuffled),
        ("batch-5", good[4]),
        ("batch-6", good[5]),
    ]
    return [Batch(name, part.reset_index(drop=True)) for name, part in named]


def problems(
    batch: pd.DataFrame,
    fold: pd.Series,
    stored: set[str],
    unreadable: set[str],
    start_share: float | None,
) -> list[str]:
    """Reasons to refuse a batch. An empty list means it may be used for training.

    ``fold`` maps every known lesion to its fold, and ``stored`` holds the lesions already accepted.
    """
    found, ids = [], batch["lesion_id"]

    def note(count: int, text: str) -> None:
        if count:
            found.append(f"{count} {text}")

    note(int(ids.duplicated().sum()), "lesions appear twice in the batch")
    note(int(ids.isin(stored).sum()), "lesions are already stored")
    note(int((~ids.isin(fold.index)).sum()), "lesions are unknown")
    note(int(ids.map(fold).isin((GATE_FOLD, FINAL_FOLD)).sum()), "lesions are kept for testing")
    note(int((~batch["label"].isin(CLASSES)).sum()), "labels are not one of the seven")
    note(int(ids.isin(unreadable).sum()), "lesions have a photo that cannot be read")
    share = float((batch["label"] == "mel").mean()) if len(batch) else 0.0
    if not len(batch):
        found.append("the batch is empty")
    elif start_share is not None and not start_share / 3 <= share <= start_share * 3:
        found.append(f"{share:.1%} melanomas, against {start_share:.1%} at the start")
    return found

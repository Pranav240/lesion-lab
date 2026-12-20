"""Lesion-level metrics.

A lesion photographed five times should not count five times, so image probabilities are averaged
per lesion before anything is scored. All functions below take one row per lesion unless they say
otherwise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from lesionlab.config import CLASSES, MEL, TARGET_SPECIFICITY


@dataclass(frozen=True)
class LesionScores:
    lesion_id: np.ndarray
    y: np.ndarray
    prob: np.ndarray  # (n_lesions, n_classes)


def to_lesions(lesion_id: np.ndarray, y: np.ndarray, prob: np.ndarray) -> LesionScores:
    """Average image probabilities within each lesion."""
    ids, inverse, counts = np.unique(lesion_id, return_inverse=True, return_counts=True)
    total = np.zeros((len(ids), prob.shape[1]))
    np.add.at(total, inverse, prob)
    label = np.full(len(ids), -1)
    label[inverse] = y
    if (label[inverse] != y).any():
        raise ValueError("a lesion has images with different labels")
    return LesionScores(ids, label, total / counts[:, None])


def cutoff_at_specificity(
    score: np.ndarray, positive: np.ndarray, target: float = TARGET_SPECIFICITY
) -> float:
    """Lowest cutoff whose specificity is at least ``target``. Flag a lesion when score > cutoff."""
    negatives = np.sort(score[~positive])
    if len(negatives) == 0:
        raise ValueError("need at least one negative to set a cutoff")
    if not 0 < target <= 1:
        raise ValueError("target specificity must be in (0, 1]")
    # The small epsilon stops 0.9 * 10 = 9.000000000000002 from being rounded up to 10.
    return float(negatives[int(np.ceil(target * len(negatives) - 1e-9)) - 1])


def recall_specificity(flagged: np.ndarray, positive: np.ndarray) -> tuple[float, float]:
    return float(flagged[positive].mean()), float((~flagged[~positive]).mean())


def per_class_table(y: np.ndarray, prob: np.ndarray) -> pd.DataFrame:
    """Recall, precision, F1 and AUROC for each class, using the highest-probability class."""
    pred = prob.argmax(1)
    rows = []
    for k, name in enumerate(CLASSES):
        is_k, said_k = y == k, pred == k
        hit = int((is_k & said_k).sum())
        n, n_pred = int(is_k.sum()), int(said_k.sum())
        recall = hit / n if n else np.nan
        precision = hit / n_pred if n_pred else np.nan
        # With zero hits F1 is 0, even when the class was never predicted.
        f1 = 2 * hit / (n + n_pred) if n else np.nan
        auroc = roc_auc_score(is_k, prob[:, k]) if 0 < n < len(y) else np.nan
        rows.append((name, n, recall, precision, f1, auroc))
    columns = ["class", "lesions", "recall", "precision", "f1", "auroc"]
    return pd.DataFrame(rows, columns=columns)


def balanced_accuracy(y: np.ndarray, pred: np.ndarray) -> float:
    """Mean of the per-class recalls, over the classes that are present."""
    return float(np.mean([(pred[y == k] == k).mean() for k in np.unique(y)]))


def confusion(y: np.ndarray, pred: np.ndarray) -> np.ndarray:
    n = len(CLASSES)
    return np.bincount(y * n + pred, minlength=n * n).reshape(n, n)


def melanoma_ranking(y: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    is_mel = y == MEL
    return {
        "auroc": float(roc_auc_score(is_mel, prob[:, MEL])),
        "auprc": float(average_precision_score(is_mel, prob[:, MEL])),
        "prevalence": float(is_mel.mean()),
    }

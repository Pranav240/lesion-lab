"""The small model (logistic regression on photo features), and the rule for replacing it."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from lesionlab.config import N_BOOTSTRAP
from lesionlab.evaluate.bootstrap import Interval, bootstrap
from lesionlab.evaluate.metrics import cutoff_at_specificity
from lesionlab.retrain.schedule import SEED

STRENGTHS = (1e-4, 1e-3, 1e-2, 1e-1)  # how freely the model may fit, smallest first
INNER_FOLDS = 5
MAX_RECALL_DROP = 0.02


@dataclass(frozen=True)
class Head:
    """Predicts melanoma or not. Plain numbers, so it can be stored as JSON and read anywhere."""

    mean: list[float]
    scale: list[float]
    weights: list[float]
    intercept: float
    strength: float
    lesions: int

    def photo_risk(self, features: np.ndarray) -> np.ndarray:
        z = (features - np.array(self.mean)) / np.array(self.scale)
        return expit(z @ np.array(self.weights) + self.intercept)

    def as_dict(self) -> dict:
        return asdict(self)


def lesion_risk(photo_risk: np.ndarray, owner: np.ndarray, n: int) -> np.ndarray:
    """Average over the photos of each lesion. ``owner`` holds the lesion number of each photo."""
    photos = np.bincount(owner, minlength=n)
    total = np.bincount(owner, photo_risk, n)
    return np.divide(total, photos, out=np.full(n, np.nan), where=photos > 0)


def log_loss(risk: np.ndarray, melanoma: np.ndarray) -> np.ndarray:
    """One value per lesion. Lower is better."""
    risk = np.clip(risk, 1e-12, 1 - 1e-12)
    return -np.where(melanoma, np.log(risk), np.log1p(-risk))


def _fit(x: np.ndarray, owner: np.ndarray, melanoma: np.ndarray, strength: float) -> Head:
    # Every lesion counts once, however many photos it has.
    weight = 1 / np.bincount(owner, minlength=len(melanoma))[owner]
    mean = np.average(x, axis=0, weights=weight)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weight))
    scale = np.where(scale > 0, scale, 1.0)
    model = LogisticRegression(alpha=1 / strength, max_iter=2000)
    model.fit((x - mean) / scale, melanoma[owner], sample_weight=weight)
    return Head(
        mean.tolist(),
        scale.tolist(),
        model.coef_[0].tolist(),
        float(model.intercept_[0]),
        strength,
        len(np.unique(owner)),
    )


def train(x: np.ndarray, owner: np.ndarray, melanoma: np.ndarray) -> Head:
    """Choose the strength by cross-validation on the training lesions only, then fit on them all.

    The folds are made here and not by a library, so a new library version cannot change them.
    """
    rng, fold = np.random.default_rng(SEED), np.empty(len(melanoma), int)
    for group in (True, False):
        members = rng.permutation(np.flatnonzero(melanoma == group))
        fold[members] = np.arange(len(members)) % INNER_FOLDS
    losses = []
    for strength in STRENGTHS:
        risk = np.empty(len(melanoma))
        for k in range(INNER_FOLDS):
            held_out = fold[owner] == k
            head = _fit(x[~held_out], owner[~held_out], melanoma, strength)
            averaged = lesion_risk(head.photo_risk(x[held_out]), owner[held_out], len(melanoma))
            risk[fold == k] = averaged[fold == k]
        losses.append(log_loss(risk, melanoma).mean())
    return _fit(x, owner, melanoma, STRENGTHS[int(np.argmin(losses))])


@dataclass(frozen=True)
class Comparison:
    old_loss: float
    new_loss: float
    difference: Interval  # new minus old, so below zero is an improvement
    old_recall: float
    new_recall: float

    def as_dict(self) -> dict:
        return asdict(self)


def recall_at_90(risk: np.ndarray, melanoma: np.ndarray) -> float:
    return float((risk[melanoma] > cutoff_at_specificity(risk, melanoma)).mean())


def compare(
    old: np.ndarray, new: np.ndarray, melanoma: np.ndarray, n_resamples: int = N_BOOTSTRAP
) -> Comparison:
    """Both models on the same lesions, resampled together within melanoma and non-melanoma."""
    a, b = log_loss(old, melanoma), log_loss(new, melanoma)
    gap = b - a
    return Comparison(
        float(a.mean()),
        float(b.mean()),
        bootstrap(lambda i: gap[i].mean(), melanoma, n_resamples, SEED),
        recall_at_90(old, melanoma),
        recall_at_90(new, melanoma),
    )


def decide(c: Comparison) -> tuple[str, str]:
    """The rule in section 5 of the plan. Returns the decision and the reason."""
    drop = c.old_recall - c.new_recall
    if c.difference.low > 0:
        return "set_aside", "clearly worse on the gate"
    if c.difference.high < 0:
        # The small allowance stops a drop of exactly 2 points from failing on rounding.
        if drop <= MAX_RECALL_DROP + 1e-9:
            return "promoted", "clearly better on the gate"
        return "kept", f"lower log loss, but melanomas found fell by {100 * drop:.1f} points"
    return "kept", "no clear difference on the gate"

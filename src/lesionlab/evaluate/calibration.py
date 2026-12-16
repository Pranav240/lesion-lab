"""Undo the class weighting, then temperature-scale, then measure calibration.

Training with class weights w makes the network estimate p(y|x) * w(y), renormalised. Subtracting
log(w) from the logits removes that distortion exactly, in the ideal case. One temperature, fitted
on the inner validation lesions only, then corrects over- or under-confidence.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax


def unweight(logits: np.ndarray, class_weights: np.ndarray) -> np.ndarray:
    return logits - np.log(class_weights)


def nll(logits: np.ndarray, y: np.ndarray) -> float:
    return float(-log_softmax(logits, axis=1)[np.arange(len(y)), y].mean())


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    result = minimize_scalar(
        lambda log_t: nll(logits / np.exp(log_t), y), bounds=(-3.0, 3.0), method="bounded"
    )
    return float(np.exp(result.x))


def calibrated_prob(
    logits: np.ndarray, class_weights: np.ndarray, temperature: float
) -> np.ndarray:
    return softmax(unweight(logits, class_weights) / temperature, axis=1)


def brier(prob: np.ndarray, y: np.ndarray) -> float:
    """Multi-class Brier score: 0 is perfect, 2 is the worst possible."""
    return float(((prob - np.eye(prob.shape[1])[y]) ** 2).sum(1).mean())


def reliability_bins(score: np.ndarray, outcome: np.ndarray, n_bins: int = 10) -> np.ndarray:
    """Equal-count bins. Columns: mean predicted, observed rate, number of lesions."""
    order = np.argsort(score, kind="stable")
    parts = [p for p in np.array_split(order, n_bins) if len(p)]
    return np.array([(score[p].mean(), outcome[p].mean(), len(p)) for p in parts])


def ece(score: np.ndarray, outcome: np.ndarray, n_bins: int = 10) -> float:
    """Expected calibration error with equal-count bins."""
    bins = reliability_bins(score, outcome, n_bins)
    return float((np.abs(bins[:, 0] - bins[:, 1]) * bins[:, 2]).sum() / bins[:, 2].sum())

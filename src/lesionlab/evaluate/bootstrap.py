"""Confidence intervals by resampling whole lesions.

Lesions are resampled within each diagnosis, so every resample keeps the class sizes. The same
resamples are used for both models in a comparison, which makes the difference a paired one.

These intervals cover sampling of lesions only. They do not cover the luck of one training run.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from lesionlab.config import N_BOOTSTRAP, SEED


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float

    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    def __str__(self) -> str:
        return f"{self.estimate:.3f} [{self.low:.3f}, {self.high:.3f}]"


def bootstrap(
    statistic: Callable[[np.ndarray], float],
    strata: np.ndarray,
    n_resamples: int = N_BOOTSTRAP,
    seed: int = SEED,
) -> Interval:
    """95% percentile interval of ``statistic(row_indices)``."""
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    values = np.empty(n_resamples)
    for b in range(n_resamples):
        values[b] = statistic(np.concatenate([rng.choice(g, len(g)) for g in groups]))
    low, high = np.percentile(values, [2.5, 97.5])
    return Interval(float(statistic(np.arange(len(strata)))), float(low), float(high))

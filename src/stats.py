"""Statistical helpers for model evaluation."""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike

from src.splits import RANDOM_STATE


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y: ArrayLike,
    score: ArrayLike,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap interval for any ``metric(y, score)``, returned as ``(lower, upper)``.

    Resamples with no large fire are skipped, and sampling continues until ``n_boot`` valid estimates exist.
    """
    targets = np.asarray(y)
    scores = np.asarray(score)
    if targets.ndim != 1 or scores.ndim != 1 or len(targets) != len(scores):
        raise ValueError("y and score must be one-dimensional arrays of equal length")
    if len(targets) == 0 or not np.any(targets == 1):
        raise ValueError("y must contain at least one positive target")
    if n_boot < 1:
        raise ValueError("n_boot must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")

    rng = np.random.default_rng(seed)
    estimates = []
    while len(estimates) < n_boot:
        batch_size = min(n_boot - len(estimates), 64)
        indices = rng.integers(0, len(targets), size=(batch_size, len(targets)))
        has_positive = np.any(targets[indices] == 1, axis=1)
        for sample_indices in indices[has_positive]:
            estimates.append(metric(targets[sample_indices], scores[sample_indices]))

    lower, upper = np.quantile(estimates, [alpha / 2, 1 - alpha / 2])
    return float(lower), float(upper)

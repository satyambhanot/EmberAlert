"""Statistical helpers for model evaluation."""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike


def bootstrap_ci(
    metric: Callable[[np.ndarray, np.ndarray], float],
    y: ArrayLike,
    score: ArrayLike,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Estimate a percentile confidence interval by bootstrapping rows.

    Resamples without a positive target are skipped so the metric remains
    defined, and sampling continues until ``n_boot`` valid estimates exist.

    Args:
        metric: Function that computes a scalar metric from targets and scores.
        y: Binary target values.
        score: Model scores aligned with ``y``.
        n_boot: Number of valid bootstrap estimates.
        seed: Random seed for reproducibility.
        alpha: Significance level for the two-sided interval.

    Returns:
        Lower and upper percentile bounds.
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

"""Metrics for fixed-budget fire alerts."""

import numpy as np
from numpy.typing import ArrayLike


def recall_at_budget(y: ArrayLike, score: ArrayLike, budget: float) -> float:
    """Return the share of positive targets flagged within a fixed budget.

    Scores are ranked from highest to lowest, with ties broken by input row
    order. The number of flagged rows uses Python's ``round`` behavior.
    """
    targets = np.asarray(y)
    scores = np.asarray(score)
    n_flag = round(budget * len(targets))
    order = np.argsort(-scores, kind="stable")
    return float(targets[order[:n_flag]].sum() / targets.sum())

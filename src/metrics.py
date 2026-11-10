"""Alert-budget metrics: what a duty officer gets when only a fixed share of fires can be followed up.

All ranking functions use the same tie rule as ``scripts/baseline_check.py``: fires are ranked by score from highest to
lowest, ties are broken by row order (a stable sort), and exactly ``round(budget * n)`` rows are flagged. Python's
``round`` rounds halves to the nearest even number, so 25 rows with a 10% budget flag 2 rows, not 3.

Typical use::

    from src.metrics import alert_cutoff, recall_at_budget
    cutoff = alert_cutoff(oof_scores)                    # from out-of-fold scores
    recall = recall_at_budget(y_test, test_scores, 0.10)
"""

import numpy as np


def _flagged_order(score, budget):
    """Return the row positions of the flagged fires: the ``round(budget * n)`` highest scores, ties by row order."""
    scores = np.asarray(score)
    n_flag = round(budget * len(scores))
    order = np.argsort(-scores, kind="stable")
    return order[:n_flag]


def recall_at_budget(y, score, budget):
    """Share of all large fires that are among the flagged fires.

    Args:
        y: Binary target (1 = large fire), as a pandas Series or NumPy array.
        score: Model scores aligned with ``y``; higher means more likely large.
        budget: Share of fires that can be flagged, for example 0.10.

    Returns:
        Number of large fires among the flagged rows divided by the total number of large fires.
    """
    targets = np.asarray(y)
    flagged = _flagged_order(score, budget)
    return float(targets[flagged].sum() / targets.sum())


def precision_at_budget(y, score, budget):
    """Share of the flagged fires that really are large (0.0 when nothing is flagged).

    Args:
        y: Binary target (1 = large fire), as a pandas Series or NumPy array.
        score: Model scores aligned with ``y``; higher means more likely large.
        budget: Share of fires that can be flagged, for example 0.10.

    Returns:
        Number of large fires among the flagged rows divided by the number of flagged rows.
    """
    targets = np.asarray(y)
    flagged = _flagged_order(score, budget)
    if len(flagged) == 0:
        return 0.0
    return float(targets[flagged].sum() / len(flagged))


def alert_cutoff(oof, budget=0.10):
    """Score cutoff that flags about ``budget`` of the fires, taken from out-of-fold scores.

    The cutoff is computed once on out-of-fold training scores and then applied unchanged to the test scores, so the
    test set never influences the threshold. With constant scores the cutoff equals that constant and every fire is
    flagged.

    Args:
        oof: Out-of-fold scores from the training data.
        budget: Share of fires that can be flagged.

    Returns:
        The ``100 * (1 - budget)`` percentile of ``oof``.
    """
    return float(np.percentile(oof, 100 * (1 - budget)))


def flagged_share(score, cutoff):
    """Share of scores that are greater than or equal to ``cutoff``.

    Args:
        score: Scores to compare, for example the test scores.
        cutoff: Threshold from :func:`alert_cutoff`.

    Returns:
        Fraction of ``score`` at or above the cutoff.
    """
    return float(np.mean(np.asarray(score) >= cutoff))

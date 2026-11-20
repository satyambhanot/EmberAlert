"""Alert-budget metrics: how many large fires we catch if only a fixed share of fires can be followed up.

Rows are ranked by score, ties go by row order, and exactly ``round(budget * n)`` rows are flagged. Python rounds
halves to even, so 25 rows at a 10% budget flag 2.
"""

import numpy as np

ALERT_BUDGET = 0.10  # the share of fires we can follow up, from the proposal
TIGHT_BUDGET = 0.05


def _flagged_order(score, budget):
    """Return the row positions of the flagged fires: the ``round(budget * n)`` highest scores, ties by row order."""
    scores = np.asarray(score)
    n_flag = round(budget * len(scores))
    order = np.argsort(-scores, kind="stable")
    return order[:n_flag]


def recall_at_budget(y, score, budget):
    """Share of all large fires that are among the flagged rows."""
    targets = np.asarray(y)
    flagged = _flagged_order(score, budget)
    return float(targets[flagged].sum() / targets.sum())


def precision_at_budget(y, score, budget):
    """Share of the flagged rows that are large (0.0 if nothing is flagged)."""
    targets = np.asarray(y)
    flagged = _flagged_order(score, budget)
    if len(flagged) == 0:
        return 0.0
    return float(targets[flagged].sum() / len(flagged))


def alert_cutoff(oof, budget=ALERT_BUDGET):
    """Score cutoff that flags about ``budget`` of the fires, taken from out-of-fold scores.

    It is computed once on the training out-of-fold scores and applied unchanged to the test scores, so the test set
    never sets the threshold. With constant scores the cutoff is that constant and every row is flagged.
    """
    return float(np.percentile(oof, 100 * (1 - budget)))


def flagged_share(score, cutoff):
    """Share of scores at or above the cutoff."""
    return float(np.mean(np.asarray(score) >= cutoff))

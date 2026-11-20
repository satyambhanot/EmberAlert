"""Permutation feature importance computation on raw assessment-time features."""

import pandas as pd
from sklearn.inspection import permutation_importance

from src.splits import RANDOM_STATE


def permutation_importance_table(
    fitted, X: pd.DataFrame, y, n_repeats: int = 10, seed: int = RANDOM_STATE
) -> pd.DataFrame:
    """Permutation importance of the raw input columns, scored with average precision.

    The pipeline does its own preprocessing, so each raw column is shuffled before it. That works for any model and
    avoids the bias of impurity importance. Columns: ``feature``, ``importance_mean``, ``importance_std``, largest
    first.
    """
    result = permutation_importance(
        fitted,
        X,
        y,
        scoring="average_precision",
        n_repeats=n_repeats,
        random_state=seed,
    )
    return (
        pd.DataFrame(
            {
                "feature": list(X.columns),
                "importance_mean": result["importances_mean"],
                "importance_std": result["importances_std"],
            }
        )
        .sort_values("importance_mean", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )

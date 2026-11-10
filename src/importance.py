"""Permutation feature importance computation on raw assessment-time features."""

import pandas as pd
from sklearn.inspection import permutation_importance


def permutation_importance_table(fitted, X: pd.DataFrame, y, n_repeats: int = 10, seed: int = 0) -> pd.DataFrame:
    """Compute permutation feature importance on raw input columns using average precision.

    Because `permutation_importance` is evaluated on the full fitted `Pipeline`,
    each raw input column in `X` is permuted before preprocessing (`ColumnTransformer`),
    avoiding the high-cardinality bias of tree impurity importance and working for any
    model family.

    Args:
        fitted: Fitted estimator or Pipeline supporting `average_precision` scoring.
        X: Raw feature DataFrame whose columns are permuted one at a time.
        y: Binary target Series or array aligned with `X`.
        n_repeats: Number of times to permute each feature column (defaults to 10).
        seed: Random state for reproducible column permutations (defaults to 0).

    Returns:
        pd.DataFrame: Table with columns `feature`, `importance_mean`, and `importance_std`,
            sorted descending by `importance_mean`.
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

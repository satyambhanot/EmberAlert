"""Tree-based non-linear model specifications and diagnostics for wildfire size prediction.

Includes:
- Random Forest (`random_forest`): bagging ensemble of 300 trees with `class_weight="balanced"`.
- Gradient Boosting (`gradient_boosting`): boosting ensemble of shallow decision trees using
  per-row balanced sample weights (`compute_sample_weight("balanced", y)`). Full 8-combination
  5-fold cross-validation tuning on the 22,262-row training split measured 203.6 s with
  `n_jobs=1` (`refit=False`) and 38.5 s with `n_jobs=-1` (best CV AP = 0.6255).
- Overfitting validation curve (`tree_overfitting_curve`, `plot_overfitting_curve`) across tree depths.
"""

from typing import Optional

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import validation_curve
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from src.contracts import ModelSpec
from src.features import build_preprocessor


def _random_forest_spec() -> ModelSpec:
    """Create the Random Forest model specification.

    Returns:
        ModelSpec: Specification for the class-weighted Random Forest classifier.
    """
    return ModelSpec(
        name="random_forest",
        family="non-linear",
        build_pipeline=lambda: Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=0,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        param_grid={
            "clf__max_depth": [8, 12, None],
            "clf__min_samples_leaf": [1, 3, 10],
        },
        fast_param_grid={
            "clf__max_depth": [12],
            "clf__min_samples_leaf": [3],
        },
        score_method="predict_proba",
        fit_params=None,
    )


def _gradient_boosting_spec() -> ModelSpec:
    """Create the Gradient Boosting model specification with balanced sample weights.

    Returns:
        ModelSpec: Specification for the sample-weighted Gradient Boosting classifier.
    """
    return ModelSpec(
        name="gradient_boosting",
        family="non-linear",
        build_pipeline=lambda: Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                ("clf", GradientBoostingClassifier(random_state=0)),
            ]
        ),
        param_grid={
            "clf__n_estimators": [100, 200],
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_depth": [2, 3],
        },
        fast_param_grid={
            "clf__n_estimators": [100],
            "clf__learning_rate": [0.1],
            "clf__max_depth": [3],
        },
        score_method="predict_proba",
        fit_params=lambda y: {"clf__sample_weight": compute_sample_weight("balanced", y)},
    )


def get_specs() -> list[ModelSpec]:
    """Return all tree-based model specifications.

    Returns:
        list[ModelSpec]: The configured Random Forest and Gradient Boosting specifications.
    """
    return [_random_forest_spec(), _gradient_boosting_spec()]


def tree_overfitting_curve(X, y, cv, depths=(2, 4, 8, 12, None)) -> pd.DataFrame:
    """Compute training and validation average precision across Random Forest tree depths.

    Args:
        X: Feature DataFrame.
        y: Binary target Series.
        cv: Cross-validation splitter.
        depths: Sequence of `max_depth` values to evaluate.

    Returns:
        pd.DataFrame: Table with columns `max_depth`, `train_ap`, and `val_ap`.
    """
    depth_list = list(depths)
    pipeline = _random_forest_spec().build_pipeline()
    train_scores, val_scores = validation_curve(
        pipeline,
        X,
        y,
        param_name="clf__max_depth",
        param_range=depth_list,
        cv=cv,
        scoring="average_precision",
    )
    return pd.DataFrame(
        {
            "max_depth": pd.Series(depth_list, dtype=object),
            "train_ap": train_scores.mean(axis=1),
            "val_ap": val_scores.mean(axis=1),
        }
    )


def plot_overfitting_curve(curve: pd.DataFrame) -> Figure:
    """Plot training and validation average precision versus tree `max_depth`.

    Args:
        curve: DataFrame from `tree_overfitting_curve` with columns
            `max_depth`, `train_ap`, and `val_ap`.

    Returns:
        Figure: Matplotlib figure containing the training and validation curves.
    """
    labels = ["None (unlimited)" if (d is None or pd.isna(d)) else str(int(d)) for d in curve["max_depth"]]
    x_positions = list(range(len(labels)))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(x_positions, curve["train_ap"], marker="o", label="Train AP")
    ax.plot(x_positions, curve["val_ap"], marker="s", label="Validation AP")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Max Depth (max_depth)")
    ax.set_ylabel("Average Precision (AP)")
    ax.set_title("Random Forest Bias-Variance Trade-off Across Tree Depths")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    return fig


def impurity_importance_table(fitted, top_n: Optional[int] = 15) -> pd.DataFrame:
    """Return a sorted table of tree impurity feature importances from a fitted pipeline.

    Note that impurity importance (mean decrease in Gini impurity) favours continuous
    and high-cardinality features with many distinct values over low-cardinality features.

    Args:
        fitted: Fitted Pipeline with `"prep"` and `"clf"` steps.
        top_n: Maximum number of top features to return, or `None` for all features.

    Returns:
        pd.DataFrame: Table with columns `feature` and `importance`, sorted descending.
    """
    raw_names = fitted.named_steps["prep"].get_feature_names_out()
    clean_names = [name.removeprefix("num__").removeprefix("cat__") for name in raw_names]
    importances = fitted.named_steps["clf"].feature_importances_
    table = (
        pd.DataFrame({"feature": clean_names, "importance": importances})
        .sort_values("importance", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )
    if top_n is not None:
        return table.head(top_n).reset_index(drop=True)
    return table

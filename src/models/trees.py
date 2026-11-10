"""Random Forest and Gradient Boosting specs, plus the tree diagnostics.

Gradient Boosting has no ``class_weight``, so it uses balanced sample weights. Tuning its 8-combination grid with
5-fold cross-validation on the 22,262-row training split took 203.6 s on one core and 38.5 s on all cores (best CV AP
0.6255).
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
    """Random Forest with balanced class weights."""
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
    """Gradient Boosting with balanced sample weights."""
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
    """Random Forest and Gradient Boosting."""
    return [_random_forest_spec(), _gradient_boosting_spec()]


def tree_overfitting_curve(X, y, cv, depths=(2, 4, 8, 12, None)) -> pd.DataFrame:
    """Mean train and validation average precision for each Random Forest ``max_depth``.

    Columns: ``max_depth``, ``train_ap``, ``val_ap``.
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
    """Train and validation average precision against ``max_depth``; ``None`` is drawn as "None (unlimited)"."""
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
    """Impurity importances of a fitted forest, largest first (``top_n=None`` returns all).

    Impurity importance favours features with many distinct values, so prefer permutation importance.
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

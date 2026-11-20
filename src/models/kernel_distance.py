"""Distance-based models: SVC with an RBF kernel and k-nearest neighbours.

Both depend on distances between rows, so the numeric columns are scaled.

SVC training time grows at least quadratically with the number of rows, so ``tune_fraction`` runs its grid search on a
stratified quarter of the training set; the best setting is then refitted on all of it.

k-NN has no ``class_weight``. Its scores are fractions of neighbours (for example 3 of 15), so many rows tie;
``weights="distance"`` reduces the ties.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.contracts import ModelSpec
from src.features import build_preprocessor
from src.splits import RANDOM_STATE


def _svc_spec() -> ModelSpec:
    """SVC with an RBF kernel: scaled inputs, balanced class weights, ``C`` and ``gamma`` tuned.

    ``probability`` is left at its default (off) because ``probability=True`` multiplies training time by about 5 and
    the evaluation only needs ranking scores, which ``decision_function`` provides. It is not passed explicitly:
    scikit-learn 1.9 deprecates the parameter and warns when it is set, even to False.
    """
    return ModelSpec(
        name="svc_rbf",
        family="non-linear",
        build_pipeline=lambda: Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                ("clf", SVC(kernel="rbf", class_weight="balanced")),
            ]
        ),
        param_grid={
            "clf__C": [0.5, 1, 4],
            "clf__gamma": ["scale", 0.01, 0.003],
        },
        fast_param_grid={
            "clf__C": [1],
            "clf__gamma": ["scale"],
        },
        score_method="decision_function",
        tune_fraction=0.25,
    )


def _knn_spec() -> ModelSpec:
    """k-NN: scaled inputs, number of neighbours and neighbour weighting tuned.

    The score is the (weighted) share of large fires among the neighbours, so ``predict_proba`` is used.
    """
    return ModelSpec(
        name="knn",
        family="non-linear",
        build_pipeline=lambda: Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                ("clf", KNeighborsClassifier()),
            ]
        ),
        param_grid={
            "clf__n_neighbors": [15, 31, 51],
            "clf__weights": ["uniform", "distance"],
        },
        fast_param_grid={
            "clf__n_neighbors": [31],
            "clf__weights": ["distance"],
        },
        score_method="predict_proba",
    )


def get_specs() -> list[ModelSpec]:
    """The distance-based models: k-NN and SVC with an RBF kernel."""
    return [_knn_spec(), _svc_spec()]


def score_tie_report(scores) -> dict:
    """Count tied scores: ``n_rows``, ``n_distinct`` and ``largest_tie_share`` (raises if ``scores`` is empty).

    A large tie at the cutoff moves the flagged share away from the budget, because every row at or above it is flagged.
    """
    values = np.asarray(scores).ravel()
    if values.size == 0:
        raise ValueError("scores must not be empty")
    _, counts = np.unique(values, return_counts=True)
    return {
        "n_rows": int(values.size),
        "n_distinct": int(counts.size),
        "largest_tie_share": float(counts.max() / values.size),
    }


def svc_subset_check(X, y, cv, fractions=(0.25, 0.5)) -> pd.DataFrame:
    """Search the SVC grid on each share of the rows to see if the chosen settings change.

    Uses a plain ``GridSearchCV`` rather than ``src.tuning``, so it is an independent check of the 25% shortcut.
    Returns one row per fraction with ``fraction``, ``best_params`` and ``best_cv_ap``.
    """
    spec = _svc_spec()
    rows = []
    for fraction in fractions:
        if not 0 < fraction <= 1:
            raise ValueError(f"fraction must be in (0, 1], got {fraction!r}")
        if fraction < 1:
            X_sub, _, y_sub, _ = train_test_split(X, y, train_size=fraction, stratify=y, random_state=RANDOM_STATE)
        else:
            X_sub, y_sub = X, y
        search = GridSearchCV(spec.build_pipeline(), spec.param_grid, scoring="average_precision", cv=cv)
        search.fit(X_sub, y_sub)
        rows.append({"fraction": fraction, "best_params": search.best_params_, "best_cv_ap": float(search.best_score_)})
    return pd.DataFrame(rows, columns=["fraction", "best_params", "best_cv_ap"])

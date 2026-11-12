"""Distance-based model specifications: SVC with an RBF kernel and k-nearest neighbours.

The kernel trick lets an SVM separate classes with a curved boundary by comparing rows through a similarity function
(here the RBF kernel) instead of building new features. Both models depend on distances between rows, so a column
with a large range dominates them unless every numeric column is scaled first.

SVC training time grows at least quadratically with the number of rows, so ``tune_fraction`` makes the grid search
run on a stratified quarter of the training set; the best setting is then refitted on all of it. A prototype on the
real data took about 9 s for the search and about 26 s for five out-of-fold fits.

k-NN has no ``class_weight``. Its scores are fractions of neighbours (for example 3 of 15), so many rows share the
same score and tie. ``weights="distance"`` weights each neighbour by the inverse of its distance, which reduces the
ties.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.contracts import ModelSpec
from src.features import build_preprocessor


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
        fit_params=None,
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
        fit_params=None,
    )


def get_specs() -> list[ModelSpec]:
    """The distance-based models: k-NN and SVC with an RBF kernel."""
    return [_knn_spec(), _svc_spec()]


def score_tie_report(scores) -> dict:
    """Summarise how many rows share the same score.

    Tied scores explain why a 90th-percentile cutoff can flag more or fewer than 10% of rows: every row at or above
    the cutoff is flagged, so a large tie at the cutoff moves the flagged share.

    Args:
        scores: A list or array of model scores.

    Returns:
        A dict with ``n_rows`` (number of scores), ``n_distinct`` (number of distinct values) and
        ``largest_tie_share`` (share of rows holding the most common value).

    Raises:
        ValueError: If ``scores`` is empty.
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
    """Check that tuning the SVC on a subset of the rows picks the same settings as tuning on more rows.

    For each fraction, a stratified subset of the rows is drawn (seed 0) and the SVC grid is searched on it with a
    plain ``GridSearchCV`` scored by average precision. A fraction of 1 uses every row. This does not use
    ``src.tuning``, so it is an independent check of that shortcut.

    Args:
        X: Feature matrix.
        y: Binary target series.
        cv: Cross-validation splitter, for example from ``src.splits.make_cv``.
        fractions: Share of the rows to tune on, each in (0, 1].

    Returns:
        One row per fraction, in the order given, with columns ``fraction``, ``best_params`` and ``best_cv_ap``.
    """
    spec = _svc_spec()
    rows = []
    for fraction in fractions:
        if not 0 < fraction <= 1:
            raise ValueError(f"fraction must be in (0, 1], got {fraction!r}")
        if fraction < 1:
            X_sub, _, y_sub, _ = train_test_split(X, y, train_size=fraction, stratify=y, random_state=0)
        else:
            X_sub, y_sub = X, y
        search = GridSearchCV(spec.build_pipeline(), spec.param_grid, scoring="average_precision", cv=cv)
        search.fit(X_sub, y_sub)
        rows.append({"fraction": fraction, "best_params": search.best_params_, "best_cv_ap": float(search.best_score_)})
    return pd.DataFrame(rows, columns=["fraction", "best_params", "best_cv_ap"])

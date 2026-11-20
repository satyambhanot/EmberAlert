"""Tune a model, score it out of fold and fit it on the full training set.

``tune`` picks hyperparameters with a grid search scored by average precision. ``oof_scores`` gives the out-of-fold
scores used to set the alert cutoff, so the test set is never involved in choosing it.
"""

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from src.contracts import ModelSpec


@dataclass(frozen=True)
class TunedModel:
    """The outcome of tuning one model.

    Attributes:
        spec: The model spec that was tuned.
        best_params: The winning grid point, with ``clf__`` keys. Empty if there was nothing to tune.
        best_cv_ap: Mean cross-validated average precision of the winner. NaN if there was nothing to tune.
        estimator: An unfitted pipeline with ``best_params`` already set.
    """

    spec: ModelSpec
    best_params: dict
    best_cv_ap: float
    estimator: Pipeline


def tuned_from_params(spec: ModelSpec, best_params: dict) -> TunedModel:
    """Wrap known settings (for example saved ones) in a ``TunedModel``, without any search.

    ``best_cv_ap`` is NaN because nothing was scored. ``best_params`` may be empty.
    """
    return TunedModel(
        spec=spec,
        best_params=best_params,
        best_cv_ap=float("nan"),
        estimator=spec.build_pipeline().set_params(**best_params),
    )


def stratified_subsample(
    X: pd.DataFrame,
    y: pd.Series,
    fraction: float,
    random_state: int = 0,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Take a random subset that keeps the share of large fires.

    Args:
        X: Feature matrix.
        y: Binary target.
        fraction: Share of rows to keep, in (0, 1]. A value of 1 returns the inputs unchanged.
        random_state: Seed, so the same rows are picked every time.

    Returns:
        The subset of ``X`` and the matching subset of ``y``.
    """
    if fraction >= 1.0:
        return X, y

    X_sub, _, y_sub, _ = train_test_split(
        X,
        y,
        train_size=fraction,
        stratify=y,
        random_state=random_state,
    )
    return X_sub, y_sub


def tune(
    spec: ModelSpec,
    X: pd.DataFrame,
    y: pd.Series,
    cv: Any,
    fast: bool = False,
) -> TunedModel:
    """Grid-search a model and return its best settings.

    If ``spec.tune_fraction`` is below 1, the search runs on a stratified subset of the rows (the final model is still
    fitted on all of them later). Sample weights from ``spec.fit_params`` are computed on the rows the search uses.

    Args:
        spec: The model to tune.
        X: Training features.
        y: Training target.
        cv: Cross-validation splitter, for example from ``src.splits.make_cv``.
        fast: Search ``spec.fast_param_grid`` (one combination) instead of the full grid, if the spec has one.

    Returns:
        A ``TunedModel``. If the grid is empty, no search runs.
    """
    grid = spec.fast_param_grid if (fast and spec.fast_param_grid is not None) else spec.param_grid

    if not grid:
        return tuned_from_params(spec, {})

    X_search, y_search = stratified_subsample(X, y, fraction=spec.tune_fraction, random_state=0)
    fit_params = spec.fit_params(y_search) if spec.fit_params is not None else {}

    searcher = GridSearchCV(
        estimator=spec.build_pipeline(),
        param_grid=grid,
        scoring="average_precision",
        cv=cv,
        refit=False,
        n_jobs=1,
    )
    searcher.fit(X_search, y_search, **fit_params)

    estimator = spec.build_pipeline().set_params(**searcher.best_params_)

    return TunedModel(
        spec=spec,
        best_params=searcher.best_params_,
        best_cv_ap=float(searcher.best_score_),
        estimator=estimator,
    )


def score(spec: ModelSpec, fitted: Pipeline, X: pd.DataFrame) -> np.ndarray:
    """Score rows with the method the spec names (``decision_function`` or ``predict_proba``).

    Args:
        spec: The model spec, which says which method to call.
        fitted: A fitted pipeline.
        X: Features to score.

    Returns:
        One score per row. For ``predict_proba`` this is the probability of a large fire (column 1).
    """
    scores = getattr(fitted, spec.score_method)(X)
    return scores[:, 1] if scores.ndim == 2 else scores


def oof_scores(tuned: TunedModel, X: pd.DataFrame, y: pd.Series, cv: Any) -> np.ndarray:
    """Score every training row with a model that did not see that row.

    Each fold fits a fresh copy of the estimator on the other folds, using that fold's own sample weights if the spec
    has any, and scores the held-out fold.

    Args:
        tuned: The tuning result, with the unfitted estimator.
        X: Training features.
        y: Training target.
        cv: Cross-validation splitter.

    Returns:
        An array with one out-of-fold score per row, in the same order as ``y``.
    """
    oof = np.full(len(y), np.nan)
    spec = tuned.spec

    for train_idx, val_idx in cv.split(X, y):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]

        estimator = clone(tuned.estimator)
        fit_params = spec.fit_params(y_train) if spec.fit_params is not None else {}
        estimator.fit(X_train, y_train, **fit_params)

        oof[val_idx] = score(spec, estimator, X.iloc[val_idx])

    assert not np.isnan(oof).any(), "Some rows were not scored"
    return oof


def fit_final(tuned: TunedModel, X: pd.DataFrame, y: pd.Series) -> Pipeline:
    """Fit a copy of the tuned estimator on all the training rows.

    Args:
        tuned: The tuning result, with the unfitted estimator.
        X: Training features.
        y: Training target.

    Returns:
        The fitted pipeline.
    """
    estimator = clone(tuned.estimator)
    fit_params = tuned.spec.fit_params(y) if tuned.spec.fit_params is not None else {}
    estimator.fit(X, y, **fit_params)
    return estimator

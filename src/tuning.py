"""Tune a model, score it out of fold and fit it on the full training set.

``tune`` picks hyperparameters with a grid search scored by average precision. ``oof_scores`` gives the out-of-fold
scores used to set the alert cutoff, so the test set is never involved in choosing it.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from src.contracts import ModelSpec
from src.splits import RANDOM_STATE


@dataclass(frozen=True)
class TunedModel:
    """A model with its chosen settings.

    ``best_params`` has ``clf__`` keys (empty if untuned), ``best_cv_ap`` is NaN if untuned, and ``estimator`` is an
    unfitted pipeline with the settings applied.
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
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Random subset of the rows that keeps the share of large fires. A ``fraction`` of 1 returns the inputs."""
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
    """Grid-search a model by average precision and return its best settings.

    With ``spec.tune_fraction`` below 1 the search uses a stratified subset of the rows; the final fit still uses all
    of them. ``fast`` searches ``spec.fast_param_grid`` instead, if the spec has one. An empty grid means no search.
    """
    grid = spec.fast_param_grid if (fast and spec.fast_param_grid is not None) else spec.param_grid

    if not grid:
        return tuned_from_params(spec, {})

    X_search, y_search = stratified_subsample(X, y, fraction=spec.tune_fraction)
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
    """One score per row from the method the spec names. For ``predict_proba`` that is the large-fire column."""
    scores = getattr(fitted, spec.score_method)(X)
    return scores[:, 1] if scores.ndim == 2 else scores


def oof_scores(tuned: TunedModel, X: pd.DataFrame, y: pd.Series, cv: Any) -> np.ndarray:
    """Score every training row with a model that never saw it, in the row order of ``y``.

    Each fold fits a fresh copy on the other folds, with sample weights computed on those rows if the spec has any.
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
    """Fit a copy of the tuned estimator on all the training rows."""
    estimator = clone(tuned.estimator)
    fit_params = tuned.spec.fit_params(y) if tuned.spec.fit_params is not None else {}
    estimator.fit(X, y, **fit_params)
    return estimator

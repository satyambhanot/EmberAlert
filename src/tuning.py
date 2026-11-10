"""Hyperparameter tuning with stratified subsampling and budget routing."""

from dataclasses import dataclass
from typing import Any, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from src.contracts import ModelSpec, validate_spec


@dataclass(frozen=True)
class TunedModel:
    """Hyperparameter tuning result containing the best parameters and unfitted estimator."""

    spec: ModelSpec
    best_params: dict
    best_cv_ap: float
    estimator: Pipeline


def stratified_subsample(
    X: pd.DataFrame,
    y: pd.Series,
    fraction: float,
    random_state: int = 0,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract a stratified subset of features and targets of size ``fraction``.

    Args:
        X: Feature matrix.
        y: Binary target series.
        fraction: Proportion of samples to retain, in (0, 1].
        random_state: Random state for deterministic subsampling.

    Returns:
        Subsampled (X_sub, y_sub) as a tuple of DataFrame and Series.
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
    """Tune a model pipeline using cross-validated average precision.

    Args:
        spec: Validated model specification.
        X: Training features.
        y: Training target.
        cv: Cross-validation splitter (e.g. StratifiedKFold).
        fast: Whether to use fast_param_grid if provided.

    Returns:
        TunedModel with optimal hyperparameters and an unfitted Pipeline.
    """
    validate_spec(spec)

    grid = spec.fast_param_grid if (fast and spec.fast_param_grid is not None) else spec.param_grid

    if not grid:
        return TunedModel(
            spec=spec,
            best_params={},
            best_cv_ap=float(np.nan),
            estimator=spec.build_pipeline(),
        )

    if spec.tune_fraction < 1.0:
        X_search, y_search = stratified_subsample(X, y, fraction=spec.tune_fraction, random_state=0)
    else:
        X_search, y_search = X, y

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


def score(
    spec: ModelSpec,
    fitted: Pipeline,
    X: pd.DataFrame,
) -> np.ndarray:
    """Compute 1-D prediction scores for X using the model's configured scoring method.

    Args:
        spec: Model specification describing score_method.
        fitted: Fitted pipeline estimator.
        X: Feature matrix.

    Returns:
        1-D array of decision scores or positive-class probabilities.
    """
    method = getattr(fitted, spec.score_method)
    scores = method(X)
    if isinstance(scores, pd.DataFrame) or isinstance(scores, pd.Series):
        scores = scores.to_numpy()
    scores = np.asarray(scores)
    if scores.ndim == 2:
        return scores[:, 1]
    return scores


def oof_scores(
    tuned: TunedModel,
    X: pd.DataFrame,
    y: pd.Series,
    cv: Any,
) -> np.ndarray:
    """Compute out-of-fold predictions on the training set across CV splits.

    Args:
        tuned: TunedModel containing spec and estimator.
        X: Feature matrix.
        y: Target series.
        cv: Cross-validation splitter yielding (train_idx, val_idx).

    Returns:
        1-D array of out-of-fold scores of length len(y), with no NaN values.
    """
    oof = np.full(len(y), np.nan)
    spec = tuned.spec

    for train_idx, val_idx in cv.split(X, y):
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_val = X.iloc[val_idx]

        estimator = clone(tuned.estimator)
        fit_params = spec.fit_params(y_train) if spec.fit_params is not None else {}
        estimator.fit(X_train, y_train, **fit_params)

        val_scores = score(spec, estimator, X_val)
        oof[val_idx] = val_scores

    assert not np.isnan(oof).any(), "Out-of-fold scores contain NaN values"
    return oof


def fit_final(
    tuned: TunedModel,
    X: pd.DataFrame,
    y: pd.Series,
) -> Pipeline:
    """Clone and fit the tuned estimator on the entire dataset.

    Args:
        tuned: TunedModel containing spec and estimator with best hyperparameters.
        X: Feature matrix.
        y: Target series.

    Returns:
        Fitted pipeline estimator.
    """
    estimator = clone(tuned.estimator)
    fit_params = tuned.spec.fit_params(y) if tuned.spec.fit_params is not None else {}
    estimator.fit(X, y, **fit_params)
    return estimator

"""Shared model interfaces and validation."""

import re
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

FAMILIES = ("baseline", "linear", "non-linear")
SCORE_METHODS = ("decision_function", "predict_proba")


@dataclass(frozen=True)
class ModelSpec:
    """Describe a model pipeline and its evaluation settings."""

    name: str
    family: str
    build_pipeline: Callable[[], Pipeline]
    param_grid: dict
    score_method: str
    fit_params: Optional[Callable[[pd.Series], dict]] = None
    tune_fraction: float = 1.0
    fast_param_grid: Optional[dict] = None


@dataclass(frozen=True)
class ModelResult:
    """Store the evaluation results for one fitted model."""

    name: str
    family: str
    best_params: dict
    oof_ap: float
    train_ap: float
    test_ap: float
    test_roc_auc: float
    recall_10: float
    recall_10_ci: tuple
    recall_5: float
    recall_5_ci: tuple
    precision_10: float
    cutoff: float
    flagged_share: float
    test_scores: np.ndarray


def validate_spec(spec: ModelSpec) -> None:
    """Raise ``ValueError`` when a model specification violates the shared contract."""
    name = spec.name
    if not isinstance(name, str) or re.fullmatch(r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*", name) is None:
        raise ValueError(f"Model {name!r} must have a non-empty snake_case name")
    if spec.family not in FAMILIES:
        raise ValueError(f"Model {name!r} has an unsupported family: {spec.family!r}")
    if spec.score_method not in SCORE_METHODS:
        raise ValueError(f"Model {name!r} has an unsupported score_method: {spec.score_method!r}")

    for grid_name, grid in (("param_grid", spec.param_grid), ("fast_param_grid", spec.fast_param_grid)):
        if grid is not None and any(not isinstance(key, str) or not key.startswith("clf__") for key in grid):
            raise ValueError(f"Model {name!r} has a {grid_name} key that does not start with 'clf__'")

    pipeline = spec.build_pipeline()
    if list(pipeline.named_steps) != ["prep", "clf"]:
        raise ValueError(f"Model {name!r} pipeline steps must be named ['prep', 'clf']")
    if not 0 < spec.tune_fraction <= 1:
        raise ValueError(f"Model {name!r} tune_fraction must be in (0, 1]")
    if spec.fit_params is not None:
        fit_params = spec.fit_params(pd.Series([0, 1]))
        if any(not isinstance(key, str) or not key.startswith("clf__") for key in fit_params):
            raise ValueError(f"Model {name!r} fit_params keys must start with 'clf__'")

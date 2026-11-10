from dataclasses import FrozenInstanceError
from unittest.mock import patch

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from src.contracts import ModelSpec
from src.features import build_preprocessor
from src.splits import make_cv
from src.tuning import TunedModel, stratified_subsample, tune


def _make_logreg_spec(**overrides):
    spec_dict = {
        "name": "logreg",
        "family": "linear",
        "build_pipeline": lambda: Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
            ]
        ),
        "param_grid": {"clf__C": [0.1, 1.0]},
        "fast_param_grid": {"clf__C": [0.1]},
        "score_method": "decision_function",
        "fit_params": None,
        "tune_fraction": 1.0,
    }
    spec_dict.update(overrides)
    return ModelSpec(**spec_dict)


def test_stratified_subsample_size_and_balance(wildfire_sample):
    X, y = wildfire_sample
    assert len(X) == 3000
    assert y.sum() == 100

    X_sub, y_sub = stratified_subsample(X, y, fraction=0.25, random_state=0)

    assert 749 <= len(X_sub) <= 751
    assert 24 <= y_sub.sum() <= 26
    assert len(X_sub) == len(y_sub)
    assert (X_sub.index == y_sub.index).all()


def test_stratified_subsample_deterministic(wildfire_sample):
    X, y = wildfire_sample
    X1, y1 = stratified_subsample(X, y, fraction=0.2, random_state=42)
    X2, y2 = stratified_subsample(X, y, fraction=0.2, random_state=42)

    pd_testing = pytest.importorskip("pandas.testing")
    pd_testing.assert_frame_equal(X1, X2)
    pd_testing.assert_series_equal(y1, y2)


def test_stratified_subsample_full_fraction(wildfire_sample):
    X, y = wildfire_sample
    X_sub, y_sub = stratified_subsample(X, y, fraction=1.0)
    assert len(X_sub) == len(X)
    assert len(y_sub) == len(y)


def test_tune_picks_best_param_from_grid(wildfire_sample):
    X, y = wildfire_sample
    spec = _make_logreg_spec(param_grid={"clf__C": [0.1, 1.0]}, fast_param_grid=None)
    cv = make_cv(n_splits=3)

    result = tune(spec, X, y, cv=cv, fast=False)

    assert isinstance(result, TunedModel)
    assert result.spec == spec
    assert result.best_params["clf__C"] in [0.1, 1.0]
    assert result.best_cv_ap > 0.1
    assert result.estimator.get_params()["clf__C"] == result.best_params["clf__C"]


def test_tune_empty_grid_bypasses_search(wildfire_sample):
    X, y = wildfire_sample
    spec = _make_logreg_spec(param_grid={})
    cv = make_cv(n_splits=3)

    with patch("src.tuning.GridSearchCV") as mock_grid:
        result = tune(spec, X, y, cv=cv, fast=False)
        mock_grid.assert_not_called()

    assert result.best_params == {}
    assert np.isnan(result.best_cv_ap)
    assert result.spec == spec
    assert isinstance(result.estimator, Pipeline)


def test_tune_fast_grid_searched_when_fast_is_true(wildfire_sample):
    X, y = wildfire_sample
    spec = _make_logreg_spec(
        param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0]},
        fast_param_grid={"clf__C": [0.1]},
    )
    cv = make_cv(n_splits=3)

    result = tune(spec, X, y, cv=cv, fast=True)

    assert result.best_params == {"clf__C": 0.1}


def test_tune_routes_fit_params_correctly(wildfire_sample):
    X, y = wildfire_sample
    spec = _make_logreg_spec(
        fit_params=lambda y_target: {"clf__sample_weight": compute_sample_weight("balanced", y_target)}
    )
    cv = make_cv(n_splits=3)

    result = tune(spec, X, y, cv=cv, fast=False)
    assert result.best_params["clf__C"] in [0.1, 1.0]


def test_tune_fraction_subsamples_input_for_search(wildfire_sample):
    X, y = wildfire_sample
    spec = _make_logreg_spec(tune_fraction=0.25)
    cv = make_cv(n_splits=3)

    captured_sizes = []

    from sklearn.model_selection import GridSearchCV

    original_fit = GridSearchCV.fit

    def spy_fit(self, X_data, y_data, **kwargs):
        captured_sizes.append(len(X_data))
        return original_fit(self, X_data, y_data, **kwargs)

    with patch.object(GridSearchCV, "fit", side_effect=spy_fit, autospec=True):
        tune(spec, X, y, cv=cv, fast=False)

    assert len(captured_sizes) == 1
    assert 749 <= captured_sizes[0] <= 751


def test_tune_estimator_is_unfitted(wildfire_sample):
    X, y = wildfire_sample
    spec = _make_logreg_spec()
    cv = make_cv(n_splits=3)

    result = tune(spec, X, y, cv=cv, fast=False)

    clf = result.estimator.named_steps["clf"]
    assert not hasattr(clf, "coef_")
    assert not hasattr(clf, "classes_")


def test_tuned_model_dataclass_is_frozen():
    spec = _make_logreg_spec(param_grid={})
    model = TunedModel(spec=spec, best_params={}, best_cv_ap=0.5, estimator=spec.build_pipeline())

    with pytest.raises(FrozenInstanceError):
        model.best_cv_ap = 0.6

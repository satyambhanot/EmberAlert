from dataclasses import FrozenInstanceError
from unittest.mock import patch

import numpy as np
import pandas.testing as pdt
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.class_weight import compute_sample_weight

from src.contracts import ModelSpec
from src.features import build_preprocessor
from src.splits import make_cv
from src.tuning import TunedModel, fit_final, oof_scores, score, stratified_subsample, tune, tuned_from_params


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

    pdt.assert_frame_equal(X1, X2)
    pdt.assert_series_equal(y1, y2)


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


def test_tune_searches_only_the_fast_grid_when_fast_is_true(wildfire_sample):
    X, y = wildfire_sample
    spec = _make_logreg_spec(
        param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0]},
        fast_param_grid={"clf__C": [0.1]},
    )
    searched_grids = []

    def spy_grid_search(**kwargs):
        searched_grids.append(kwargs["param_grid"])
        return GridSearchCV(**kwargs)

    with patch("src.tuning.GridSearchCV", side_effect=spy_grid_search):
        result = tune(spec, X, y, cv=make_cv(n_splits=3), fast=True)

    assert searched_grids == [{"clf__C": [0.1]}]
    assert result.best_params == {"clf__C": 0.1}


def test_tune_uses_the_full_grid_when_fast_is_false(wildfire_sample):
    X, y = wildfire_sample
    spec = _make_logreg_spec(
        param_grid={"clf__C": [0.1, 1.0]},
        fast_param_grid={"clf__C": [0.1]},
    )
    searched_grids = []

    def spy_grid_search(**kwargs):
        searched_grids.append(kwargs["param_grid"])
        return GridSearchCV(**kwargs)

    with patch("src.tuning.GridSearchCV", side_effect=spy_grid_search):
        tune(spec, X, y, cv=make_cv(n_splits=3), fast=False)

    assert searched_grids == [{"clf__C": [0.1, 1.0]}]


def test_tune_computes_fit_params_on_the_rows_it_searches(wildfire_sample):
    X, y = wildfire_sample
    received_sizes = []

    def fit_params(y_search):
        received_sizes.append(len(y_search))
        return {"clf__sample_weight": compute_sample_weight("balanced", y_search)}

    spec = _make_logreg_spec(fit_params=fit_params, tune_fraction=0.5)

    result = tune(spec, X, y, cv=make_cv(n_splits=3), fast=False)

    assert received_sizes == [1500]
    assert result.best_params["clf__C"] in [0.1, 1.0]


def test_tune_fraction_subsamples_input_for_search(wildfire_sample):
    X, y = wildfire_sample
    spec = _make_logreg_spec(tune_fraction=0.25)
    cv = make_cv(n_splits=3)

    captured_sizes = []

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


def test_oof_scores_complete_and_predictive(wildfire_sample):
    X, y = wildfire_sample
    spec = _make_logreg_spec(param_grid={})
    cv = make_cv(n_splits=5)
    tuned = tune(spec, X, y, cv=cv, fast=False)

    oof = oof_scores(tuned, X, y, cv=cv)

    assert len(oof) == 3000
    assert not np.isnan(oof).any()

    assert average_precision_score(y, oof) > 0.1


def test_oof_scores_deterministic(wildfire_sample):
    X, y = wildfire_sample
    spec = _make_logreg_spec(param_grid={})
    cv = make_cv(n_splits=3)
    tuned = tune(spec, X, y, cv=cv, fast=False)

    oof1 = oof_scores(tuned, X, y, cv=cv)
    oof2 = oof_scores(tuned, X, y, cv=cv)

    np.testing.assert_allclose(oof1, oof2)


def test_oof_scores_computes_weights_for_each_training_fold(wildfire_sample):
    X, y = wildfire_sample
    received = []

    def fit_params(y_fold):
        received.append(y_fold)
        return {"clf__sample_weight": compute_sample_weight("balanced", y_fold)}

    spec = _make_logreg_spec(param_grid={}, fit_params=fit_params)
    cv = make_cv(n_splits=5)
    tuned = tune(spec, X, y, cv=cv, fast=False)
    received.clear()

    oof_scores(tuned, X, y, cv=cv)

    expected = [y.iloc[train_idx] for train_idx, _ in cv.split(X, y)]
    assert len(received) == 5
    for got, want in zip(received, expected, strict=True):
        assert got.index.equals(want.index)


def test_score_predict_proba_shape_and_range(wildfire_sample):
    X, y = wildfire_sample
    spec = ModelSpec(
        name="dummy_test",
        family="baseline",
        build_pipeline=lambda: Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                ("clf", DummyClassifier(strategy="prior")),
            ]
        ),
        param_grid={},
        score_method="predict_proba",
    )
    pipeline = spec.build_pipeline()
    pipeline.fit(X, y)

    scores = score(spec, pipeline, X.iloc[:10])

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (10,)
    assert ((scores >= 0.0) & (scores <= 1.0)).all()


def test_score_decision_function_shape(wildfire_sample):
    X, y = wildfire_sample
    spec = ModelSpec(
        name="linear_svc_test",
        family="linear",
        build_pipeline=lambda: Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                ("clf", LinearSVC(max_iter=1000)),
            ]
        ),
        param_grid={},
        score_method="decision_function",
    )
    pipeline = spec.build_pipeline()
    pipeline.fit(X, y)

    scores = score(spec, pipeline, X.iloc[:10])

    assert isinstance(scores, np.ndarray)
    assert scores.shape == (10,)


def test_fit_final_returns_fitted_pipeline_and_can_score(wildfire_sample):
    X, y = wildfire_sample
    spec = _make_logreg_spec()
    cv = make_cv(n_splits=3)
    tuned = tune(spec, X, y, cv=cv, fast=False)

    fitted = fit_final(tuned, X, y)

    assert isinstance(fitted, Pipeline)
    clf = fitted.named_steps["clf"]
    assert hasattr(clf, "coef_")

    scores = score(spec, fitted, X.iloc[:15])
    assert scores.shape == (15,)
    assert not np.isnan(scores).any()


def test_tuned_from_params_sets_the_params_without_searching():
    spec = _make_logreg_spec()
    tuned = tuned_from_params(spec, {"clf__C": 10.0})
    assert tuned.best_params == {"clf__C": 10.0}
    assert tuned.estimator.get_params()["clf__C"] == 10.0
    assert np.isnan(tuned.best_cv_ap)
    assert not hasattr(tuned.estimator.named_steps["clf"], "coef_")

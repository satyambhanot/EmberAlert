import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.contracts import validate_spec
from src.features import NUMERIC_FEATURES, build_features, make_target
from src.models.linear import explain_logreg, get_specs


def _linear_svc_spec():
    specs = {spec.name: spec for spec in get_specs()}
    assert "linear_svc" in specs
    return specs["linear_svc"]


def _logreg_spec():
    specs = {spec.name: spec for spec in get_specs()}
    assert "logreg" in specs
    return specs["logreg"]


def test_get_specs_returns_both_linear_specs():
    specs = get_specs()
    assert [spec.name for spec in specs] == ["linear_svc", "logreg"]
    assert all(spec.family == "linear" for spec in specs)
    assert all(validate_spec(spec) is None for spec in specs)


def test_linear_svc_settings():
    spec = _linear_svc_spec()
    pipeline = spec.build_pipeline()

    assert list(pipeline.named_steps) == ["prep", "clf"]
    assert isinstance(pipeline.named_steps["clf"], LinearSVC)
    assert pipeline.named_steps["clf"].class_weight == "balanced"
    assert pipeline.named_steps["clf"].max_iter == 10000
    assert spec.param_grid == {"clf__C": [0.01, 0.1, 1.0]}
    assert spec.fast_param_grid == {"clf__C": [0.1]}
    assert spec.score_method == "decision_function"
    assert spec.fit_params is None


def test_linear_svc_decision_scores_and_no_probabilities(wildfire_sample):
    X, y = wildfire_sample
    pipeline = _linear_svc_spec().build_pipeline().fit(X, y)

    scores = pipeline.decision_function(X.iloc[:10])

    assert scores.shape == (10,)
    assert not hasattr(pipeline, "predict_proba")


def test_logistic_regression_settings():
    spec = _logreg_spec()
    pipeline = spec.build_pipeline()

    assert list(pipeline.named_steps) == ["prep", "clf"]
    assert isinstance(pipeline.named_steps["clf"], LogisticRegression)
    assert pipeline.named_steps["clf"].class_weight == "balanced"
    assert pipeline.named_steps["clf"].max_iter == 3000
    assert spec.score_method == "decision_function"
    assert spec.fit_params is None


def test_preprocessor_scales_numeric_features(wildfire_sample):
    X, _ = wildfire_sample
    preprocessor = _logreg_spec().build_pipeline().named_steps["prep"]
    transformed = preprocessor.fit_transform(X)
    numeric = transformed[:, : len(NUMERIC_FEATURES)].toarray()

    np.testing.assert_allclose(numeric.mean(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(numeric.std(axis=0), 1, atol=1e-6)


def test_parameter_grids():
    spec = _logreg_spec()

    assert spec.param_grid == {"clf__C": [0.01, 0.1, 1.0, 10.0]}
    assert spec.fast_param_grid == {"clf__C": [0.1]}
    assert spec.fast_param_grid["clf__C"][0] in spec.param_grid["clf__C"]


def test_stronger_regularization_reduces_coefficient_norm(wildfire_sample):
    X, y = wildfire_sample
    norms = []

    for C in (0.001, 10):
        pipeline = _logreg_spec().build_pipeline().set_params(clf__C=C)
        pipeline.fit(X, y)
        norms.append(np.linalg.norm(pipeline.named_steps["clf"].coef_))

    assert norms[0] < norms[1]


def test_explain_logreg_returns_sorted_coefficients_and_odds_ratios(wildfire_sample):
    X, y = wildfire_sample
    fitted = _logreg_spec().build_pipeline().fit(X, y)

    table = explain_logreg(fitted)

    assert isinstance(table, pd.DataFrame)
    assert len(table) == 15
    assert list(table.columns) == ["feature", "coefficient", "odds_ratio"]
    assert table["coefficient"].abs().is_monotonic_decreasing
    np.testing.assert_allclose(table["odds_ratio"], np.exp(table["coefficient"]))
    assert not table["feature"].str.startswith(("num__", "cat__")).any()


@pytest.mark.integration
def test_logreg_coefficient_directions_on_full_data(raw_full):
    X, y = build_features(raw_full), make_target(raw_full)
    fitted = _logreg_spec().build_pipeline().fit(X, y)
    table = explain_logreg(fitted, top_n=len(fitted.named_steps["clf"].coef_[0]))
    coefficients = table.set_index("feature")["coefficient"]

    assert coefficients["relative_humidity"] < 0
    assert coefficients["wind_speed_kmh"] > 0
    assert coefficients["temperature_c"] > 0

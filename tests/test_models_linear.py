import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.contracts import validate_spec
from src.features import NUMERIC_FEATURES, build_features, make_target
from src.models.linear import explain_logreg, get_specs


def test_get_specs_returns_valid_logistic_regression():
    specs = get_specs()
    assert len(specs) == 1
    assert specs[0].name == "logreg"
    assert specs[0].family == "linear"
    assert validate_spec(specs[0]) is None


def test_logistic_regression_settings():
    spec = get_specs()[0]
    pipeline = spec.build_pipeline()

    assert list(pipeline.named_steps) == ["prep", "clf"]
    assert isinstance(pipeline.named_steps["clf"], LogisticRegression)
    assert pipeline.named_steps["clf"].class_weight == "balanced"
    assert pipeline.named_steps["clf"].max_iter == 3000
    assert spec.fit_params is None


def test_preprocessor_scales_numeric_features(wildfire_sample):
    X, _ = wildfire_sample
    preprocessor = get_specs()[0].build_pipeline().named_steps["prep"]
    transformed = preprocessor.fit_transform(X)
    numeric = transformed[:, : len(NUMERIC_FEATURES)].toarray()

    np.testing.assert_allclose(numeric.mean(axis=0), 0, atol=1e-6)
    np.testing.assert_allclose(numeric.std(axis=0), 1, atol=1e-6)


def test_parameter_grids():
    spec = get_specs()[0]

    assert spec.param_grid == {"clf__C": [0.01, 0.1, 1.0, 10.0]}
    assert spec.fast_param_grid == {"clf__C": [0.1]}
    assert spec.fast_param_grid["clf__C"][0] in spec.param_grid["clf__C"]


def test_stronger_regularization_reduces_coefficient_norm(wildfire_sample):
    X, y = wildfire_sample
    coefficients = []

    for C in (0.001, 10):
        pipeline = get_specs()[0].build_pipeline().set_params(clf__C=C)
        pipeline.fit(X, y)
        coefficients.append(np.linalg.norm(pipeline.named_steps["clf"].coef_))

    assert coefficients[0] < coefficients[1]


def test_explain_logreg_returns_sorted_coefficients_and_odds_ratios(wildfire_sample):
    X, y = wildfire_sample
    fitted = get_specs()[0].build_pipeline().fit(X, y)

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
    fitted = get_specs()[0].build_pipeline().fit(X, y)
    table = explain_logreg(fitted, top_n=len(fitted.named_steps["clf"].coef_[0]))
    coefficients = table.set_index("feature")["coefficient"]

    assert coefficients["relative_humidity"] < 0
    assert coefficients["wind_speed_kmh"] > 0
    assert coefficients["temperature_c"] > 0

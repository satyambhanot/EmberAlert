import numpy as np
from sklearn.linear_model import LogisticRegression

from src.contracts import validate_spec
from src.features import NUMERIC_FEATURES
from src.models.linear import get_specs


def _logreg_spec():
    specs = {spec.name: spec for spec in get_specs()}
    assert "logreg" in specs
    return specs["logreg"]


def test_get_specs_returns_the_logistic_regression_spec():
    specs = get_specs()
    assert [spec.name for spec in specs] == ["logreg"]
    assert specs[0].family == "linear"
    assert validate_spec(specs[0]) is None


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

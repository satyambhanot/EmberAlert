"""Unit tests for the SVC specification in src/models/kernel_distance.py."""

import numpy as np
import pytest
from sklearn.model_selection import ParameterGrid

from src.contracts import validate_spec
from src.features import NUMERIC_FEATURES
from src.models.kernel_distance import get_specs


@pytest.fixture(scope="module")
def spec():
    """The single SVC spec."""
    specs = get_specs()
    assert len(specs) == 1
    return specs[0]


@pytest.fixture(scope="module")
def fitted_svc(spec, wildfire_sample):
    """SVC pipeline fitted once on the sample."""
    X, y = wildfire_sample
    pipeline = spec.build_pipeline()
    pipeline.fit(X, y)
    return pipeline


def test_kernel_distance_contract(spec):
    assert spec.name == "svc_rbf"
    assert spec.family == "non-linear"
    validate_spec(spec)


def test_svc_settings(spec):
    clf = spec.build_pipeline().named_steps["clf"]
    assert spec.tune_fraction == 0.25
    assert spec.score_method == "decision_function"
    assert clf.class_weight == "balanced"
    # Off by default; scikit-learn 1.9+ reports the deprecated default as the string "deprecated".
    assert clf.probability in (False, "deprecated")
    assert clf.kernel == "rbf"


def test_svc_has_no_predict_proba(fitted_svc):
    assert hasattr(fitted_svc, "predict_proba") is False


def test_svc_decision_function_scores(fitted_svc, wildfire_sample):
    X, _ = wildfire_sample
    scores = fitted_svc.decision_function(X.iloc[:10])
    assert scores.ndim == 1
    assert scores.shape == (10,)


def test_svc_scales_numeric_features(spec, wildfire_sample):
    X, y = wildfire_sample
    prep = spec.build_pipeline().named_steps["prep"]
    transformed = prep.fit_transform(X, y)
    transformed = transformed.toarray() if hasattr(transformed, "toarray") else np.asarray(transformed)
    numeric_block = transformed[:, : len(NUMERIC_FEATURES)]
    assert np.allclose(numeric_block.mean(axis=0), 0, atol=1e-6)
    assert np.allclose(numeric_block.std(axis=0), 1, atol=1e-6)


def test_svc_grid_sizes(spec):
    assert len(ParameterGrid(spec.param_grid)) == 9
    assert spec.fast_param_grid is not None
    assert len(ParameterGrid(spec.fast_param_grid)) == 1

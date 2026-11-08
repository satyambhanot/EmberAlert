"""Unit tests for tree-based model specifications in src/models/trees.py."""

import numpy as np
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler

from src.contracts import validate_spec
from src.models.trees import get_specs


def _get_rf_spec():
    specs = {spec.name: spec for spec in get_specs()}
    assert "random_forest" in specs
    return specs["random_forest"]


def test_random_forest_contract():
    spec = _get_rf_spec()
    assert spec.name == "random_forest"
    assert spec.family == "non-linear"
    assert spec.score_method == "predict_proba"
    assert spec.fit_params is None
    validate_spec(spec)


def test_random_forest_step_names():
    spec = _get_rf_spec()
    pipeline = spec.build_pipeline()
    assert list(pipeline.named_steps) == ["prep", "clf"]


def test_random_forest_no_scaling():
    spec = _get_rf_spec()
    prep = spec.build_pipeline().named_steps["prep"]
    for _, transformer, _ in prep.transformers:
        if hasattr(transformer, "steps"):
            for _, step in transformer.steps:
                assert not isinstance(step, StandardScaler)
        else:
            assert not isinstance(transformer, StandardScaler)


def test_random_forest_class_weights():
    spec = _get_rf_spec()
    clf = spec.build_pipeline().named_steps["clf"]
    assert clf.class_weight == "balanced"


def test_random_forest_grid_sizes():
    spec = _get_rf_spec()
    assert len(ParameterGrid(spec.param_grid)) == 9
    assert spec.fast_param_grid is not None
    assert len(ParameterGrid(spec.fast_param_grid)) == 1


def test_random_forest_deterministic(wildfire_sample):
    X, y = wildfire_sample
    spec = _get_rf_spec()

    pipe1 = spec.build_pipeline()
    pipe2 = spec.build_pipeline()

    pipe1.fit(X, y)
    pipe2.fit(X, y)

    proba1 = pipe1.predict_proba(X)
    proba2 = pipe2.predict_proba(X)
    assert np.allclose(proba1, proba2)

"""Unit tests for tree-based model specifications and diagnostics in src/models/trees.py."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.preprocessing import StandardScaler

from src.contracts import validate_spec
from src.models.trees import (
    get_specs,
    impurity_importance_table,
    plot_overfitting_curve,
    tree_overfitting_curve,
)
from src.splits import make_cv


def _get_spec_by_name(name: str):
    specs = {spec.name: spec for spec in get_specs()}
    assert name in specs
    return specs[name]


@pytest.fixture(scope="module")
def sample_curve(wildfire_sample):
    """Overfitting curve on the sample, computed once for the tests in this module."""
    X, y = wildfire_sample
    return tree_overfitting_curve(X, y, make_cv(), depths=(2, None))


@pytest.fixture(scope="module")
def fitted_rf(wildfire_sample):
    """Random Forest pipeline fitted once on the sample for importance tests."""
    X, y = wildfire_sample
    pipe = _get_spec_by_name("random_forest").build_pipeline()
    pipe.fit(X, y)
    return pipe


def test_trees_contract():
    specs = get_specs()
    assert sorted(spec.name for spec in specs) == ["gradient_boosting", "random_forest"]
    for spec in specs:
        assert spec.family == "non-linear"
        assert spec.score_method == "predict_proba"
        validate_spec(spec)


def test_random_forest_step_names():
    spec = _get_spec_by_name("random_forest")
    pipeline = spec.build_pipeline()
    assert list(pipeline.named_steps) == ["prep", "clf"]


def test_random_forest_no_scaling():
    spec = _get_spec_by_name("random_forest")
    prep = spec.build_pipeline().named_steps["prep"]
    for _, transformer, _ in prep.transformers:
        if hasattr(transformer, "steps"):
            for _, step in transformer.steps:
                assert not isinstance(step, StandardScaler)
        else:
            assert not isinstance(transformer, StandardScaler)


def test_random_forest_class_weights():
    spec = _get_spec_by_name("random_forest")
    clf = spec.build_pipeline().named_steps["clf"]
    assert clf.class_weight == "balanced"


def test_random_forest_grid_sizes():
    spec = _get_spec_by_name("random_forest")
    assert len(ParameterGrid(spec.param_grid)) == 9
    assert spec.fast_param_grid is not None
    assert len(ParameterGrid(spec.fast_param_grid)) == 1


def test_random_forest_deterministic(wildfire_sample):
    X, y = wildfire_sample
    spec = _get_spec_by_name("random_forest")

    pipe1 = spec.build_pipeline()
    pipe2 = spec.build_pipeline()

    pipe1.fit(X, y)
    pipe2.fit(X, y)

    proba1 = pipe1.predict_proba(X)
    proba2 = pipe2.predict_proba(X)
    assert np.allclose(proba1, proba2)


def test_gradient_boosting_weights():
    spec = _get_spec_by_name("gradient_boosting")
    assert spec.fit_params is not None
    params = spec.fit_params(pd.Series([0, 0, 0, 1]))
    assert list(params.keys()) == ["clf__sample_weight"]
    expected = np.array([2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0, 2.0])
    assert np.allclose(params["clf__sample_weight"], expected, atol=1e-4)


def test_gradient_boosting_weights_change_model(wildfire_sample):
    X, y = wildfire_sample
    spec = _get_spec_by_name("gradient_boosting")
    assert spec.fit_params is not None

    pipe_unweighted = spec.build_pipeline()
    pipe_weighted = spec.build_pipeline()

    pipe_unweighted.fit(X, y)
    pipe_weighted.fit(X, y, **spec.fit_params(y))

    mean_unweighted = pipe_unweighted.predict_proba(X)[:, 1].mean()
    mean_weighted = pipe_weighted.predict_proba(X)[:, 1].mean()
    assert mean_weighted > mean_unweighted


def test_gradient_boosting_routed_through_search(wildfire_sample):
    X, y = wildfire_sample
    spec = _get_spec_by_name("gradient_boosting")
    assert spec.fit_params is not None
    assert spec.fast_param_grid is not None

    search = GridSearchCV(spec.build_pipeline(), spec.fast_param_grid, cv=3)
    search.fit(X, y, **spec.fit_params(y))

    expected_best = {k: v[0] for k, v in spec.fast_param_grid.items()}
    assert search.best_params_ == expected_best


def test_gradient_boosting_grid_sizes():
    spec = _get_spec_by_name("gradient_boosting")
    assert len(ParameterGrid(spec.param_grid)) == 8
    assert spec.fast_param_grid is not None
    assert len(ParameterGrid(spec.fast_param_grid)) == 1


def test_tree_overfitting_curve_table(sample_curve):
    curve = sample_curve
    assert isinstance(curve, pd.DataFrame)
    assert list(curve.columns) == ["max_depth", "train_ap", "val_ap"]
    assert len(curve) == 2
    assert list(curve["max_depth"]) == [2, None]


def test_tree_overfitting_curve_unlimited_depth_overfits(sample_curve):
    curve = sample_curve
    unlimited_row = curve[curve["max_depth"].isna()].iloc[0]
    assert (unlimited_row["train_ap"] - unlimited_row["val_ap"]) > 0.2


def test_tree_overfitting_curve_shallow_tree_gap(sample_curve):
    curve = sample_curve
    shallow_row = curve[curve["max_depth"] == 2].iloc[0]
    assert (shallow_row["train_ap"] - shallow_row["val_ap"]) < 0.2


def test_plot_overfitting_curve(sample_curve):
    curve = sample_curve
    fig = plot_overfitting_curve(curve)
    try:
        assert isinstance(fig, Figure)
        assert len(fig.axes) == 1
        ax = fig.axes[0]
        assert len(ax.lines) == 2
        assert ax.get_legend() is not None
        tick_labels = [t.get_text() for t in ax.get_xticklabels()]
        assert tick_labels[-1] == "None (unlimited)"
    finally:
        plt.close(fig)


def test_impurity_importance_top_15(fitted_rf):
    table = impurity_importance_table(fitted_rf, top_n=15)
    assert isinstance(table, pd.DataFrame)
    assert list(table.columns) == ["feature", "importance"]
    assert len(table) == 15
    assert (table["importance"] >= 0).all()
    assert table["importance"].is_monotonic_decreasing


def test_impurity_importance_all_features_sum_to_one(fitted_rf):
    table = impurity_importance_table(fitted_rf, top_n=None)
    assert len(table) > 15
    assert np.isclose(table["importance"].sum(), 1.0, atol=1e-6)


def test_impurity_importance_clean_names(fitted_rf):
    table = impurity_importance_table(fitted_rf, top_n=None)
    for name in table["feature"]:
        assert not name.startswith("num__")
        assert not name.startswith("cat__")

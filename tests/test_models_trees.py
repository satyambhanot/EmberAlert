"""Unit tests for tree-based model specifications and diagnostics in src/models/trees.py."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.model_selection import GridSearchCV, ParameterGrid
from sklearn.preprocessing import StandardScaler

from src.contracts import validate_spec
from src.models.trees import get_specs, plot_overfitting_curve, tree_overfitting_curve
from src.splits import make_cv

_CACHED_CURVE: pd.DataFrame | None = None


def _get_spec_by_name(name: str):
    specs = {spec.name: spec for spec in get_specs()}
    assert name in specs
    return specs[name]


def _get_sample_overfitting_curve(wildfire_sample) -> pd.DataFrame:
    global _CACHED_CURVE
    if _CACHED_CURVE is None:
        X, y = wildfire_sample
        _CACHED_CURVE = tree_overfitting_curve(X, y, make_cv(), depths=(2, None))
    return _CACHED_CURVE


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


def test_tree_overfitting_curve_table(wildfire_sample):
    curve = _get_sample_overfitting_curve(wildfire_sample)
    assert isinstance(curve, pd.DataFrame)
    assert list(curve.columns) == ["max_depth", "train_ap", "val_ap"]
    assert len(curve) == 2
    assert list(curve["max_depth"]) == [2, None]


def test_tree_overfitting_curve_unlimited_depth_overfits(wildfire_sample):
    curve = _get_sample_overfitting_curve(wildfire_sample)
    unlimited_row = curve[curve["max_depth"].isna()].iloc[0]
    assert (unlimited_row["train_ap"] - unlimited_row["val_ap"]) > 0.2


def test_tree_overfitting_curve_shallow_tree_gap(wildfire_sample):
    curve = _get_sample_overfitting_curve(wildfire_sample)
    shallow_row = curve[curve["max_depth"] == 2].iloc[0]
    assert (shallow_row["train_ap"] - shallow_row["val_ap"]) < 0.2


def test_plot_overfitting_curve(wildfire_sample):
    curve = _get_sample_overfitting_curve(wildfire_sample)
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

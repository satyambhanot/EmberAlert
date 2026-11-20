"""Integration smoke test running all discovered models through run_all in fast mode.

Marked ``@pytest.mark.integration`` so it does not run in the fast unit-test suite.
Tests end-to-end integration across all team members' modules on the full dataset.
"""

import json

import numpy as np
import pandas as pd
import pytest

from src.contracts import ModelResult
from src.features import build_features, make_target
from src.registry import discover_specs
from src.runner import run_all
from src.splits import make_cv, stratified_split

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def full_split(raw_full):
    """Full dataset split into stratified train and test sets (80/20, seed 0)."""
    X = build_features(raw_full)
    y = make_target(raw_full)
    X_train, X_test, y_train, y_test = stratified_split(X, y)
    cv = make_cv()
    return X_train, y_train, X_test, y_test, cv


@pytest.fixture(scope="module")
def integration_dir(tmp_path_factory):
    """Temporary directory for integration test outputs."""
    return tmp_path_factory.mktemp("integration_smoke")


@pytest.fixture(scope="module")
def integration_results(full_split, integration_dir):
    """Run all discovered specs in fast mode with tuning on the full dataset."""
    X_train, y_train, X_test, y_test, cv = full_split
    specs = discover_specs()
    return run_all(
        specs,
        X_train,
        y_train,
        X_test,
        y_test,
        cv=cv,
        fast=True,
        run_tuning=True,
        results_dir=integration_dir,
    )


def test_one_row_per_spec(integration_results):
    """Exactly 8 results returned: 2 baselines, 2 linear, 4 non-linear."""
    assert len(integration_results) == 8
    expected_names = [
        "dummy",
        "size_only_logreg",
        "linear_svc",
        "logreg",
        "gradient_boosting",
        "knn",
        "random_forest",
        "svc_rbf",
    ]
    assert [r.name for r in integration_results] == expected_names
    for r in integration_results:
        assert isinstance(r, ModelResult)


def test_dummy_equals_test_prevalence(integration_results, full_split):
    """Dummy baseline test AP is within 0.01 of the test prevalence (~0.033)."""
    _, _, _, y_test, _ = full_split
    prevalence = float(y_test.mean())
    dummy = next(r for r in integration_results if r.name == "dummy")
    assert dummy.test_ap == pytest.approx(prevalence, abs=0.01)


def test_families(integration_results):
    """At least 2 non-linear model rows exist in the results."""
    families = [r.family for r in integration_results]
    assert families.count("baseline") == 2
    assert families.count("linear") == 2
    assert families.count("non-linear") >= 2


def test_ranges(integration_results):
    """Every flagged_share, recall, precision, and AP is bounded in [0, 1]."""
    for r in integration_results:
        assert 0.0 <= r.flagged_share <= 1.0
        assert 0.0 <= r.recall_10 <= 1.0
        assert 0.0 <= r.recall_5 <= 1.0
        assert 0.0 <= r.precision_10 <= 1.0
        assert 0.0 <= r.oof_ap <= 1.0
        assert 0.0 <= r.train_ap <= 1.0
        assert 0.0 <= r.test_ap <= 1.0
        assert 0.0 <= r.test_roc_auc <= 1.0
        assert r.recall_10_ci[0] <= r.recall_10 <= r.recall_10_ci[1]
        assert r.recall_5_ci[0] <= r.recall_5 <= r.recall_5_ci[1]


def test_baseline_gap(integration_results):
    """Every non-dummy model beats the Dummy baseline's test AP by at least 0.2."""
    dummy = next(r for r in integration_results if r.name == "dummy")
    for r in integration_results:
        if r.name != "dummy":
            assert r.test_ap >= dummy.test_ap + 0.2, (
                f"{r.name} failed to beat dummy by 0.2 (gap: {r.test_ap - dummy.test_ap:.4f})"
            )


def test_determinism(integration_results, full_split, integration_dir):
    """Rerunning the pipeline with cached parameters produces identical numbers."""
    X_train, y_train, X_test, y_test, cv = full_split
    specs = discover_specs()
    cached_results = run_all(
        specs,
        X_train,
        y_train,
        X_test,
        y_test,
        cv=cv,
        fast=True,
        run_tuning=False,
        results_dir=integration_dir,
    )

    for r_tuned, r_cached in zip(integration_results, cached_results, strict=True):
        assert r_tuned.name == r_cached.name
        assert r_tuned.oof_ap == pytest.approx(r_cached.oof_ap)
        assert r_tuned.train_ap == pytest.approx(r_cached.train_ap)
        assert r_tuned.test_ap == pytest.approx(r_cached.test_ap)
        assert r_tuned.test_roc_auc == pytest.approx(r_cached.test_roc_auc)
        assert r_tuned.recall_10 == pytest.approx(r_cached.recall_10)
        assert r_tuned.recall_10_ci == pytest.approx(r_cached.recall_10_ci)
        assert r_tuned.recall_5 == pytest.approx(r_cached.recall_5)
        assert r_tuned.recall_5_ci == pytest.approx(r_cached.recall_5_ci)
        assert r_tuned.precision_10 == pytest.approx(r_cached.precision_10)
        assert r_tuned.cutoff == pytest.approx(r_cached.cutoff)
        assert r_tuned.flagged_share == pytest.approx(r_cached.flagged_share)
        np.testing.assert_allclose(r_tuned.test_scores, r_cached.test_scores)


def test_result_files_written(integration_results, integration_dir):
    """Verify best_params.json, cv_summary.csv, and test_metrics.csv exist with valid content."""
    params_path = integration_dir / "best_params.json"
    cv_path = integration_dir / "cv_summary.csv"
    test_path = integration_dir / "test_metrics.csv"

    assert params_path.exists()
    assert cv_path.exists()
    assert test_path.exists()

    with open(params_path) as f:
        saved_params = json.load(f)
    for r in integration_results:
        assert r.name in saved_params

    cv_df = pd.read_csv(cv_path)
    assert len(cv_df) == 8
    assert list(cv_df.columns) == ["name", "family", "oof_ap", "train_ap"]

    test_df = pd.read_csv(test_path)
    assert len(test_df) == 8
    assert "test_ap" in test_df.columns
    assert "recall_10" in test_df.columns

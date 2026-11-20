import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.contracts import ModelResult, ModelSpec
from src.features import build_preprocessor
from src.runner import run_all
from src.splits import make_cv


def _create_specs():
    dummy_spec = ModelSpec(
        name="dummy",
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

    logreg_spec = ModelSpec(
        name="logreg",
        family="linear",
        build_pipeline=lambda: Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                ("clf", LogisticRegression(max_iter=500, class_weight="balanced")),
            ]
        ),
        param_grid={"clf__C": [0.1, 1.0]},
        fast_param_grid={"clf__C": [0.1]},
        score_method="decision_function",
    )
    return [dummy_spec, logreg_spec]


@pytest.fixture
def train_test_split_sample(wildfire_sample):
    X, y = wildfire_sample
    X_train, X_test = X.iloc[:1500], X.iloc[1500:]
    y_train, y_test = y.iloc[:1500], y.iloc[1500:]
    return X_train, y_train, X_test, y_test


def test_run_all_returns_results_in_order(train_test_split_sample, tmp_path):
    X_train, y_train, X_test, y_test = train_test_split_sample
    specs = _create_specs()
    cv = make_cv(n_splits=3)

    results = run_all(
        specs,
        X_train,
        y_train,
        X_test,
        y_test,
        cv=cv,
        fast=True,
        run_tuning=True,
        results_dir=tmp_path,
    )

    assert len(results) == 2
    assert isinstance(results[0], ModelResult)
    assert isinstance(results[1], ModelResult)
    assert results[0].name == "dummy"
    assert results[1].name == "logreg"


def test_dummy_equals_test_prevalence(train_test_split_sample, tmp_path):
    X_train, y_train, X_test, y_test = train_test_split_sample
    specs = [_create_specs()[0]]
    cv = make_cv(n_splits=3)

    results = run_all(
        specs,
        X_train,
        y_train,
        X_test,
        y_test,
        cv=cv,
        fast=True,
        run_tuning=True,
        results_dir=tmp_path,
    )

    dummy_result = results[0]
    prevalence = float(y_test.mean())
    assert dummy_result.test_ap == pytest.approx(prevalence, abs=0.01)


def test_files_written_with_expected_columns(train_test_split_sample, tmp_path):
    X_train, y_train, X_test, y_test = train_test_split_sample
    specs = _create_specs()
    cv = make_cv(n_splits=3)

    run_all(
        specs,
        X_train,
        y_train,
        X_test,
        y_test,
        cv=cv,
        fast=True,
        run_tuning=True,
        results_dir=tmp_path,
    )

    best_params_file = tmp_path / "best_params.json"
    cv_summary_file = tmp_path / "cv_summary.csv"
    test_metrics_file = tmp_path / "test_metrics.csv"

    assert best_params_file.exists()
    assert cv_summary_file.exists()
    assert test_metrics_file.exists()

    with open(best_params_file, "r") as f:
        params = json.load(f)
    assert "dummy" in params
    assert "logreg" in params

    cv_df = pd.read_csv(cv_summary_file)
    assert list(cv_df.columns) == ["name", "family", "oof_ap", "train_ap"]
    assert len(cv_df) == 2

    test_df = pd.read_csv(test_metrics_file)
    assert "test_ap" in test_df.columns
    assert "recall_10" in test_df.columns
    assert len(test_df) == 2


def test_cached_run_avoids_gridsearch(train_test_split_sample, tmp_path):
    X_train, y_train, X_test, y_test = train_test_split_sample
    specs = _create_specs()
    cv = make_cv(n_splits=3)

    cached_params = {"dummy": {}, "logreg": {"clf__C": 0.1}}
    with open(tmp_path / "best_params.json", "w") as f:
        json.dump(cached_params, f)

    with patch("src.tuning.GridSearchCV") as mock_grid:
        results = run_all(
            specs,
            X_train,
            y_train,
            X_test,
            y_test,
            cv=cv,
            fast=False,
            run_tuning=False,
            results_dir=tmp_path,
        )
        mock_grid.assert_not_called()

    assert results[1].best_params == {"clf__C": 0.1}


def test_fast_mode_uses_fast_param_grid(train_test_split_sample, tmp_path):
    X_train, y_train, X_test, y_test = train_test_split_sample
    specs = [_create_specs()[1]]
    searched_grids = []

    def spy_grid_search(**kwargs):
        searched_grids.append(kwargs["param_grid"])
        return GridSearchCV(**kwargs)

    with patch("src.tuning.GridSearchCV", side_effect=spy_grid_search):
        results = run_all(
            specs,
            X_train,
            y_train,
            X_test,
            y_test,
            cv=make_cv(n_splits=3),
            fast=True,
            run_tuning=True,
            results_dir=tmp_path,
        )

    assert searched_grids == [{"clf__C": [0.1]}]
    assert results[0].best_params == {"clf__C": 0.1}


def test_cached_run_without_a_params_file_raises(train_test_split_sample, tmp_path):
    X_train, y_train, X_test, y_test = train_test_split_sample

    with pytest.raises(FileNotFoundError, match="run_tuning=True"):
        run_all(
            _create_specs(),
            X_train,
            y_train,
            X_test,
            y_test,
            cv=make_cv(n_splits=3),
            run_tuning=False,
            results_dir=tmp_path,
        )


def test_cached_run_with_a_missing_model_raises(train_test_split_sample, tmp_path):
    X_train, y_train, X_test, y_test = train_test_split_sample
    (tmp_path / "best_params.json").write_text(json.dumps({"dummy": {}}))

    with pytest.raises(ValueError, match="logreg"):
        run_all(
            _create_specs(),
            X_train,
            y_train,
            X_test,
            y_test,
            cv=make_cv(n_splits=3),
            run_tuning=False,
            results_dir=tmp_path,
        )


def test_tuning_a_subset_keeps_the_other_saved_params(train_test_split_sample, tmp_path):
    X_train, y_train, X_test, y_test = train_test_split_sample
    (tmp_path / "best_params.json").write_text(json.dumps({"other_model": {"clf__C": 4}}))

    run_all(
        [_create_specs()[1]],
        X_train,
        y_train,
        X_test,
        y_test,
        cv=make_cv(n_splits=3),
        fast=True,
        run_tuning=True,
        results_dir=tmp_path,
    )

    saved = json.loads((tmp_path / "best_params.json").read_text())
    assert saved == {"other_model": {"clf__C": 4}, "logreg": {"clf__C": 0.1}}


def test_run_all_determinism(train_test_split_sample, tmp_path):
    X_train, y_train, X_test, y_test = train_test_split_sample
    specs = _create_specs()
    cv = make_cv(n_splits=3)

    dir1 = tmp_path / "run1"
    dir2 = tmp_path / "run2"

    res1 = run_all(
        specs,
        X_train,
        y_train,
        X_test,
        y_test,
        cv=cv,
        fast=True,
        run_tuning=True,
        results_dir=dir1,
    )
    res2 = run_all(
        specs,
        X_train,
        y_train,
        X_test,
        y_test,
        cv=cv,
        fast=True,
        run_tuning=True,
        results_dir=dir2,
    )

    for r1, r2 in zip(res1, res2, strict=True):
        assert r1.name == r2.name
        assert r1.oof_ap == pytest.approx(r2.oof_ap)
        assert r1.train_ap == pytest.approx(r2.train_ap)
        assert r1.test_ap == pytest.approx(r2.test_ap)
        assert r1.test_roc_auc == pytest.approx(r2.test_roc_auc)
        assert r1.recall_10 == pytest.approx(r2.recall_10)
        assert r1.recall_10_ci == pytest.approx(r2.recall_10_ci)
        assert r1.recall_5 == pytest.approx(r2.recall_5)
        assert r1.recall_5_ci == pytest.approx(r2.recall_5_ci)
        assert r1.precision_10 == pytest.approx(r2.precision_10)
        assert r1.cutoff == pytest.approx(r2.cutoff)
        assert r1.flagged_share == pytest.approx(r2.flagged_share)
        np.testing.assert_allclose(r1.test_scores, r2.test_scores)


def test_run_all_ranges(train_test_split_sample, tmp_path):
    X_train, y_train, X_test, y_test = train_test_split_sample
    specs = _create_specs()
    cv = make_cv(n_splits=3)

    results = run_all(
        specs,
        X_train,
        y_train,
        X_test,
        y_test,
        cv=cv,
        fast=True,
        run_tuning=True,
        results_dir=tmp_path,
    )

    for r in results:
        assert 0.0 <= r.flagged_share <= 1.0
        assert 0.0 <= r.recall_10 <= 1.0
        assert 0.0 <= r.recall_5 <= 1.0
        assert r.recall_10_ci[0] <= r.recall_10 <= r.recall_10_ci[1]
        assert r.recall_5_ci[0] <= r.recall_5 <= r.recall_5_ci[1]

"""Unit tests for permutation feature importance in src/importance.py."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from src.importance import permutation_importance_table


def _make_toy_data():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(500)
    b = rng.standard_normal(500)
    X = pd.DataFrame({"a": a, "b": b})
    y = pd.Series((a > 0).astype(int))
    return X, y


def test_informative_feature_ranks_first():
    X, y = _make_toy_data()
    clf = LogisticRegression(random_state=0).fit(X, y)

    table = permutation_importance_table(clf, X, y, n_repeats=10, seed=0)
    assert table.iloc[0]["feature"] == "a"
    imp_by_feature = table.set_index("feature")["importance_mean"]
    assert imp_by_feature["a"] > imp_by_feature["b"]


def test_importance_table_columns_and_row_count():
    X, y = _make_toy_data()
    clf = LogisticRegression(random_state=0).fit(X, y)

    table = permutation_importance_table(clf, X, y, n_repeats=5, seed=0)
    assert list(table.columns) == ["feature", "importance_mean", "importance_std"]
    assert len(table) == X.shape[1]
    assert set(table["feature"]) == set(X.columns)
    assert table["importance_mean"].is_monotonic_decreasing


def test_importance_table_deterministic():
    X, y = _make_toy_data()
    clf = LogisticRegression(random_state=0).fit(X, y)

    table1 = permutation_importance_table(clf, X, y, n_repeats=5, seed=42)
    table2 = permutation_importance_table(clf, X, y, n_repeats=5, seed=42)
    pd.testing.assert_frame_equal(table1, table2)


def test_real_size_only_pipeline_ranks_log_assessment_ha_first(wildfire_sample):
    X, y = wildfire_sample
    size_only_pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        (
                            "size",
                            make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                            ["log_assessment_ha"],
                        )
                    ],
                    remainder="drop",
                ),
            ),
            ("clf", LogisticRegression(class_weight="balanced", random_state=0)),
        ]
    )
    size_only_pipe.fit(X, y)

    table = permutation_importance_table(size_only_pipe, X, y, n_repeats=5, seed=0)
    assert len(table) == X.shape[1]
    assert table.iloc[0]["feature"] == "log_assessment_ha"
    assert table.iloc[0]["importance_mean"] > 0.1

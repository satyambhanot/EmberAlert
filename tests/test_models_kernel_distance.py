import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from src.contracts import validate_spec
from src.features import NUMERIC_FEATURES
from src.models.kernel_distance import get_specs, score_tie_report, svc_subset_check
from src.splits import make_cv


def _get_spec_by_name(name: str):
    specs = {spec.name: spec for spec in get_specs()}
    assert name in specs
    return specs[name]


@pytest.fixture(scope="module")
def spec():
    """The SVC spec."""
    return _get_spec_by_name("svc_rbf")


@pytest.fixture(scope="module")
def knn_spec():
    """The k-NN spec."""
    return _get_spec_by_name("knn")


@pytest.fixture(scope="module")
def fitted_svc(spec, wildfire_sample):
    X, y = wildfire_sample
    pipeline = spec.build_pipeline()
    pipeline.fit(X, y)
    return pipeline


def test_kernel_distance_contract(spec):
    specs = get_specs()
    assert [s.name for s in specs] == ["knn", "svc_rbf"]
    for s in specs:
        assert s.family == "non-linear"
        validate_spec(s)
    assert spec.name == "svc_rbf"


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


def test_knn_distance_weights_reduce_ties(knn_spec, wildfire_sample):
    X, y = wildfire_sample
    X_train, X_test, y_train, _ = train_test_split(X, y, test_size=1000, stratify=y, random_state=0)
    n_distinct = {}
    for weights in ("uniform", "distance"):
        pipeline = knn_spec.build_pipeline()
        pipeline.set_params(clf__n_neighbors=15, clf__weights=weights)
        pipeline.fit(X_train, y_train)
        scores = pipeline.predict_proba(X_test)[:, 1]
        n_distinct[weights] = len(np.unique(scores))
    assert n_distinct["uniform"] <= 16
    assert n_distinct["distance"] > 50


def test_score_tie_report_ties():
    report = score_tie_report([0.5] * 8 + [0.1, 0.9])
    assert report == {"n_rows": 10, "n_distinct": 3, "largest_tie_share": 0.8}


def test_score_tie_report_all_distinct():
    report = score_tie_report(np.arange(10))
    assert report["n_distinct"] == 10
    assert report["largest_tie_share"] == 0.1


def test_score_tie_report_empty():
    with pytest.raises(ValueError):
        score_tie_report([])


def test_score_tie_report_list_matches_array():
    values = [0.5] * 8 + [0.1, 0.9]
    assert score_tie_report(values) == score_tie_report(np.array(values))


def test_svc_subset_check_one_row(wildfire_sample):
    X, y = wildfire_sample
    result = svc_subset_check(X, y, make_cv(), fractions=(0.5,))
    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["fraction", "best_params", "best_cv_ap"]
    assert len(result) == 1
    assert result.loc[0, "best_cv_ap"] > 0.1
    assert set(result.loc[0, "best_params"]) == {"clf__C", "clf__gamma"}


def test_svc_subset_check_two_rows_in_order(wildfire_sample):
    X, y = wildfire_sample
    result = svc_subset_check(X, y, make_cv(), fractions=(0.5, 0.25))
    assert list(result["fraction"]) == [0.5, 0.25]


def test_svc_subset_check_rejects_a_bad_fraction(wildfire_sample):
    X, y = wildfire_sample
    with pytest.raises(ValueError, match="fraction"):
        svc_subset_check(X, y, make_cv(), fractions=(0.0,))


def test_svc_subset_check_full_fraction_uses_every_row(wildfire_sample):
    X, y = wildfire_sample
    result = svc_subset_check(X, y, make_cv(), fractions=(1.0,))
    assert list(result["fraction"]) == [1.0]
    assert result.loc[0, "best_cv_ap"] > 0.1

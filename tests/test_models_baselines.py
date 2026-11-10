import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.contracts import validate_spec
from src.models.baselines import get_specs


def test_get_specs_returns_valid_baselines():
    specs = get_specs()
    assert [spec.name for spec in specs] == ["dummy", "size_only_logreg"]
    assert all(spec.family == "baseline" for spec in specs)
    assert all(validate_spec(spec) is None for spec in specs)


@pytest.mark.parametrize("spec_index", [0, 1])
def test_baseline_pipelines_have_required_step_names(spec_index):
    spec = get_specs()[spec_index]
    assert list(spec.build_pipeline().named_steps) == ["prep", "clf"]


def test_dummy_predicts_training_prevalence(wildfire_sample):
    X, y = wildfire_sample
    pipeline = get_specs()[0].build_pipeline()
    pipeline.fit(X, y)

    sample_probabilities = pipeline.predict_proba(X.iloc[:5])
    assert sample_probabilities.shape == (5, 2)
    np.testing.assert_allclose(sample_probabilities, np.tile(sample_probabilities[0], (5, 1)))

    scores = pipeline.predict_proba(X)[:, 1]
    np.testing.assert_allclose(scores, y.mean(), atol=1e-3)
    assert average_precision_score(y, scores) == pytest.approx(y.mean(), abs=1e-3)


def test_size_only_logreg_uses_one_feature_and_positive_coefficient(wildfire_sample):
    X, y = wildfire_sample
    pipeline = get_specs()[1].build_pipeline()
    pipeline.fit(X, y)

    coefficients = pipeline.named_steps["clf"].coef_
    assert coefficients.shape == (1, 1)
    assert coefficients[0, 0] > 0


def test_size_only_logreg_ignores_other_features(wildfire_sample):
    X, y = wildfire_sample
    pipeline = get_specs()[1].build_pipeline()
    pipeline.fit(X, y)
    expected_scores = pipeline.decision_function(X)

    shuffled = X.copy()
    for column in X.columns.difference(["log_assessment_ha"]):
        shuffled[column] = X[column].sample(frac=1, random_state=0).to_numpy()

    np.testing.assert_allclose(pipeline.decision_function(shuffled), expected_scores)

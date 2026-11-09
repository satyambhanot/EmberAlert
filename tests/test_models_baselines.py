import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.contracts import validate_spec
from src.models.baselines import get_specs


def test_get_specs_returns_valid_dummy_baseline():
    specs = get_specs()
    assert len(specs) == 1
    assert specs[0].name == "dummy"
    assert specs[0].family == "baseline"
    assert validate_spec(specs[0]) is None


def test_dummy_pipeline_has_required_step_names():
    spec = get_specs()[0]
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

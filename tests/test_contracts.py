from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.contracts import ModelResult, ModelSpec, validate_spec


def _spec(**overrides):
    values = {
        "name": "valid_model",
        "family": "linear",
        "build_pipeline": lambda: Pipeline([("prep", "passthrough"), ("clf", DummyClassifier(strategy="prior"))]),
        "param_grid": {},
        "score_method": "predict_proba",
    }
    values.update(overrides)
    return ModelSpec(**values)


def test_validate_spec_accepts_valid_spec():
    assert validate_spec(_spec()) is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"name": ""}, "snake_case"),
        ({"name": "NotSnakeCase"}, "snake_case"),
        ({"name": "two__words"}, "snake_case"),
        ({"family": "nonlinear"}, "family"),
        ({"score_method": "predict"}, "score_method"),
        ({"param_grid": {"C": [1]}}, "clf__"),
        ({"fast_param_grid": {"C": [1]}}, "clf__"),
        ({"tune_fraction": 0}, "tune_fraction"),
        ({"tune_fraction": 1.5}, "tune_fraction"),
        (
            {
                "build_pipeline": lambda: Pipeline(
                    [("scaler", "passthrough"), ("model", DummyClassifier(strategy="prior"))]
                )
            },
            "steps",
        ),
        ({"fit_params": lambda y: {"sample_weight": [1, 1]}}, "fit_params"),
    ],
)
def test_validate_spec_rejects_invalid_spec(overrides, message):
    with pytest.raises(ValueError, match=message):
        validate_spec(_spec(**overrides))


def test_model_spec_is_frozen():
    spec = _spec()
    with pytest.raises(FrozenInstanceError):
        spec.name = "changed"


def test_model_result_fields_are_readable_and_frozen():
    result = ModelResult(
        name="model",
        family="baseline",
        best_params={},
        oof_ap=0.1,
        train_ap=0.1,
        test_ap=0.1,
        test_roc_auc=0.5,
        recall_10=0.1,
        recall_10_ci=(0.0, 0.2),
        recall_5=0.05,
        recall_5_ci=(0.0, 0.1),
        precision_10=0.1,
        cutoff=0.1,
        flagged_share=0.1,
        test_scores=np.array([0.1, 0.2]),
    )

    assert result.name == "model"
    np.testing.assert_array_equal(result.test_scores, [0.1, 0.2])
    with pytest.raises(FrozenInstanceError):
        result.name = "changed"

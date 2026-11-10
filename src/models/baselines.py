"""Simple baseline model specifications."""

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.contracts import ModelSpec
from src.features import build_preprocessor


def get_specs() -> list[ModelSpec]:
    """Return the baseline specifications.

    The dummy model is the floor every real model has to beat. It ignores the features and always predicts the share
    of large fires it saw in training, so its average precision equals the base rate.
    """
    return [
        ModelSpec(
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
        ),
    ]

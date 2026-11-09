"""Simple baseline model specifications."""

from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline

from src.contracts import ModelSpec
from src.features import build_preprocessor


def get_specs() -> list[ModelSpec]:
    """Return a prior baseline representing the minimum useful performance.

    This model ignores features and always predicts the training prevalence of
    large fires, giving other models a simple floor they must improve upon.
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
        )
    ]

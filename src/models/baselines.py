"""Simple baseline model specifications."""

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.contracts import ModelSpec
from src.features import build_preprocessor


def get_specs() -> list[ModelSpec]:
    """The baselines.

    ``dummy`` always predicts the training share of large fires and is the floor to beat. ``size_only_logreg`` only sees
    the fire size at assessment and shows what the other features add.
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
        ModelSpec(
            name="size_only_logreg",
            family="baseline",
            build_pipeline=lambda: Pipeline(
                [
                    ("prep", ColumnTransformer([("num", StandardScaler(), ["log_assessment_ha"])])),
                    ("clf", LogisticRegression(class_weight="balanced")),
                ]
            ),
            param_grid={},
            score_method="decision_function",
        ),
    ]

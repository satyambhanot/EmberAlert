"""Linear model specifications."""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.contracts import ModelSpec
from src.features import build_preprocessor


def get_specs() -> list[ModelSpec]:
    """Return the linear model specifications.

    Logistic Regression is the one linear model in the proposal and the fair comparison for the non-linear models.
    Numeric features are scaled, classes are balanced through ``class_weight`` and the regularisation strength ``C``
    is tuned (a prototype run chose ``C=0.1``).
    """
    return [
        ModelSpec(
            name="logreg",
            family="linear",
            build_pipeline=lambda: Pipeline(
                [
                    ("prep", build_preprocessor(scale_numeric=True)),
                    ("clf", LogisticRegression(max_iter=3000, class_weight="balanced")),
                ]
            ),
            param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0]},
            fast_param_grid={"clf__C": [0.1]},
            score_method="decision_function",
            fit_params=None,
        ),
    ]

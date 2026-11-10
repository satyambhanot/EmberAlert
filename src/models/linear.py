"""Linear model specifications."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.contracts import ModelSpec
from src.features import build_preprocessor


def get_specs() -> list[ModelSpec]:
    """Return the balanced LinearSVC and Logistic Regression specifications."""
    return [
        ModelSpec(
            name="linear_svc",
            family="linear",
            build_pipeline=lambda: Pipeline(
                [
                    ("prep", build_preprocessor(scale_numeric=True)),
                    ("clf", LinearSVC(class_weight="balanced", max_iter=10000)),
                ]
            ),
            param_grid={"clf__C": [0.01, 0.1, 1.0]},
            fast_param_grid={"clf__C": [0.1]},
            score_method="decision_function",
        ),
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
        )
    ]


def explain_logreg(fitted: Pipeline, top_n: int = 15) -> pd.DataFrame:
    """Return the largest logistic regression coefficients and their odds ratios.

    Numeric inputs are standardised, so their coefficients are comparable.

    Args:
        fitted: Fitted logistic regression pipeline.
        top_n: Maximum number of coefficients to return.

    Returns:
        DataFrame with feature names, coefficients and odds ratios, ordered by
        absolute coefficient size in descending order.
    """
    feature_names = fitted.named_steps["prep"].get_feature_names_out()
    feature_names = [name.removeprefix("num__").removeprefix("cat__") for name in feature_names]
    coefficients = fitted.named_steps["clf"].coef_[0]
    table = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "odds_ratio": np.exp(coefficients),
        }
    )
    order = table["coefficient"].abs().sort_values(ascending=False).index
    return table.reindex(order).head(top_n).reset_index(drop=True)

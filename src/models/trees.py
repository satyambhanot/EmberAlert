"""Tree-based non-linear model specifications for wildfire size prediction.

Includes:
- Random Forest (`random_forest`): bagging ensemble of 300 trees with `class_weight="balanced"`.
- Gradient Boosting (`gradient_boosting`): boosting ensemble of shallow decision trees using
  per-row balanced sample weights (`compute_sample_weight("balanced", y)`). Full 8-combination
  5-fold cross-validation tuning on the 22,262-row training split measured 203.6 s with
  `n_jobs=1` (`refit=False`) and 38.5 s with `n_jobs=-1` (best CV AP = 0.6255).
"""

from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils.class_weight import compute_sample_weight

from src.contracts import ModelSpec
from src.features import build_preprocessor


def _random_forest_spec() -> ModelSpec:
    """Create the Random Forest model specification.

    Returns:
        ModelSpec: Specification for the class-weighted Random Forest classifier.
    """
    return ModelSpec(
        name="random_forest",
        family="non-linear",
        build_pipeline=lambda: Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        class_weight="balanced",
                        random_state=0,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        param_grid={
            "clf__max_depth": [8, 12, None],
            "clf__min_samples_leaf": [1, 3, 10],
        },
        fast_param_grid={
            "clf__max_depth": [12],
            "clf__min_samples_leaf": [3],
        },
        score_method="predict_proba",
        fit_params=None,
    )


def _gradient_boosting_spec() -> ModelSpec:
    """Create the Gradient Boosting model specification with balanced sample weights.

    Returns:
        ModelSpec: Specification for the sample-weighted Gradient Boosting classifier.
    """
    return ModelSpec(
        name="gradient_boosting",
        family="non-linear",
        build_pipeline=lambda: Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=False)),
                ("clf", GradientBoostingClassifier(random_state=0)),
            ]
        ),
        param_grid={
            "clf__n_estimators": [100, 200],
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_depth": [2, 3],
        },
        fast_param_grid={
            "clf__n_estimators": [100],
            "clf__learning_rate": [0.1],
            "clf__max_depth": [3],
        },
        score_method="predict_proba",
        fit_params=lambda y: {"clf__sample_weight": compute_sample_weight("balanced", y)},
    )


def get_specs() -> list[ModelSpec]:
    """Return all tree-based model specifications.

    Returns:
        list[ModelSpec]: The configured Random Forest and Gradient Boosting specifications.
    """
    return [_random_forest_spec(), _gradient_boosting_spec()]

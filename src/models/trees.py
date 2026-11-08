"""Tree-based non-linear model specifications for wildfire size prediction."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline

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


def get_specs() -> list[ModelSpec]:
    """Return all tree-based model specifications.

    Returns:
        list[ModelSpec]: A list of tree model specifications.
    """
    return [_random_forest_spec()]

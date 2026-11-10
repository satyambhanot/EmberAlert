"""Kernel-based model specifications (SVC with an RBF kernel).

The kernel trick lets an SVM separate classes with a curved boundary by comparing rows through a similarity function
(here the RBF kernel) instead of building new features. The RBF kernel is a function of the distance between rows,
so a column with a large range dominates it unless every numeric column is scaled first.

SVC training time grows at least quadratically with the number of rows, so ``tune_fraction`` makes the grid search
run on a stratified quarter of the training set; the best setting is then refitted on all of it. A prototype on the
real data took about 9 s for the search and about 26 s for five out-of-fold fits.
"""

from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from src.contracts import ModelSpec
from src.features import build_preprocessor


def _svc_spec() -> ModelSpec:
    """SVC with an RBF kernel: scaled inputs, balanced class weights, ``C`` and ``gamma`` tuned.

    ``probability`` is left at its default (off) because ``probability=True`` multiplies training time by about 5 and
    the evaluation only needs ranking scores, which ``decision_function`` provides. It is not passed explicitly:
    scikit-learn 1.9 deprecates the parameter and warns when it is set, even to False.
    """
    return ModelSpec(
        name="svc_rbf",
        family="non-linear",
        build_pipeline=lambda: Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=True)),
                ("clf", SVC(kernel="rbf", class_weight="balanced")),
            ]
        ),
        param_grid={
            "clf__C": [0.5, 1, 4],
            "clf__gamma": ["scale", 0.01, 0.003],
        },
        fast_param_grid={
            "clf__C": [1],
            "clf__gamma": ["scale"],
        },
        score_method="decision_function",
        fit_params=None,
        tune_fraction=0.25,
    )


def get_specs() -> list[ModelSpec]:
    """The kernel model: SVC with an RBF kernel."""
    return [_svc_spec()]

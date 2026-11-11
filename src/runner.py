"""Run the whole model comparison: tune, score out of fold, fit, and evaluate once on the test set.

The tuned parameters are saved to ``best_params.json``, so a later run can skip the search with ``run_tuning=False``
and finish in a few minutes.
"""

import json
import logging
from pathlib import Path
from typing import Any, List, Union

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.contracts import ModelResult, ModelSpec, validate_spec
from src.metrics import alert_cutoff, flagged_share, precision_at_budget, recall_at_budget
from src.stats import bootstrap_ci
from src.tuning import TunedModel, fit_final, oof_scores, score, tune

logger = logging.getLogger(__name__)

BEST_PARAMS_FILE = "best_params.json"


def _read_params(path: Path) -> dict:
    """Read the saved parameters, or an empty dict if the file does not exist yet."""
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


def _tuned_from_saved(spec: ModelSpec, saved: dict, path: Path) -> TunedModel:
    """Build a ``TunedModel`` from saved parameters, without any search.

    Raises:
        FileNotFoundError: If the parameter file does not exist.
        ValueError: If the file has no entry for this model.
    """
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run once with run_tuning=True to create it.")
    if spec.name not in saved:
        raise ValueError(f"{path} has no saved parameters for '{spec.name}'. Run with run_tuning=True to add them.")
    best_params = saved[spec.name]
    return TunedModel(
        spec=spec,
        best_params=best_params,
        best_cv_ap=float("nan"),
        estimator=spec.build_pipeline().set_params(**best_params),
    )


def _recall_ci(y_test: pd.Series, test_scores, budget: float) -> tuple:
    """95% bootstrap interval for recall at the given alert budget."""
    return bootstrap_ci(lambda y_b, s_b: recall_at_budget(y_b, s_b, budget), y_test, test_scores, seed=0)


def _evaluate(
    tuned: TunedModel,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: Any,
) -> ModelResult:
    """Score one tuned model out of fold, fit it on the training set, and evaluate it once on the test set.

    The alert cutoff comes from the out-of-fold scores and is applied unchanged to the test scores.
    """
    spec = tuned.spec

    logger.info("Out-of-fold scores for %s", spec.name)
    oof = oof_scores(tuned, X_train, y_train, cv=cv)

    logger.info("Final fit for %s", spec.name)
    fitted = fit_final(tuned, X_train, y_train)
    train_scores = score(spec, fitted, X_train)
    test_scores = score(spec, fitted, X_test)

    cutoff = alert_cutoff(oof, budget=0.10)
    return ModelResult(
        name=spec.name,
        family=spec.family,
        best_params=tuned.best_params,
        oof_ap=float(average_precision_score(y_train, oof)),
        train_ap=float(average_precision_score(y_train, train_scores)),
        test_ap=float(average_precision_score(y_test, test_scores)),
        test_roc_auc=float(roc_auc_score(y_test, test_scores)),
        recall_10=recall_at_budget(y_test, test_scores, 0.10),
        recall_10_ci=_recall_ci(y_test, test_scores, 0.10),
        recall_5=recall_at_budget(y_test, test_scores, 0.05),
        recall_5_ci=_recall_ci(y_test, test_scores, 0.05),
        precision_10=precision_at_budget(y_test, test_scores, 0.10),
        cutoff=cutoff,
        flagged_share=flagged_share(test_scores, cutoff),
        test_scores=test_scores,
    )


def _write_tables(results: List[ModelResult], results_path: Path) -> None:
    """Write ``cv_summary.csv`` and ``test_metrics.csv``."""
    cv_summary = pd.DataFrame(
        [{"name": r.name, "family": r.family, "oof_ap": r.oof_ap, "train_ap": r.train_ap} for r in results]
    )
    cv_summary.to_csv(results_path / "cv_summary.csv", index=False)

    test_metrics = pd.DataFrame(
        [
            {
                "name": r.name,
                "family": r.family,
                "test_ap": r.test_ap,
                "test_roc_auc": r.test_roc_auc,
                "recall_10": r.recall_10,
                "recall_10_lo": r.recall_10_ci[0],
                "recall_10_hi": r.recall_10_ci[1],
                "recall_5": r.recall_5,
                "recall_5_lo": r.recall_5_ci[0],
                "recall_5_hi": r.recall_5_ci[1],
                "precision_10": r.precision_10,
                "cutoff": r.cutoff,
                "flagged_share": r.flagged_share,
            }
            for r in results
        ]
    )
    test_metrics.to_csv(results_path / "test_metrics.csv", index=False)


def run_all(
    specs: List[ModelSpec],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv: Any,
    fast: bool = False,
    run_tuning: bool = True,
    results_dir: Union[str, Path] = "results",
) -> List[ModelResult]:
    """Compare all models on the same split and save the results.

    With ``run_tuning=True`` every model is tuned and its best parameters are written to ``best_params.json`` (models
    not in ``specs`` keep their saved entries). With ``run_tuning=False`` the saved parameters are used and no search
    runs. Either way the function writes ``cv_summary.csv`` and ``test_metrics.csv`` to ``results_dir``.

    Args:
        specs: The models to compare.
        X_train: Training features.
        y_train: Training target.
        X_test: Test features. They are used only for the final evaluation.
        y_test: Test target.
        cv: Cross-validation splitter, for example from ``src.splits.make_cv``.
        fast: Search only each model's one-combination fast grid. Meant for quick checks, not for the final numbers.
        run_tuning: Tune the models (True) or read ``best_params.json`` (False).
        results_dir: Folder for the result files. It is created if needed.

    Returns:
        One ``ModelResult`` per spec, in the same order as ``specs``.

    Raises:
        FileNotFoundError: If ``run_tuning`` is False and ``best_params.json`` does not exist.
        ValueError: If ``run_tuning`` is False and the file has no entry for one of the models.
    """
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    params_path = results_path / BEST_PARAMS_FILE
    saved = _read_params(params_path)

    results: List[ModelResult] = []
    for spec in specs:
        validate_spec(spec)
        logger.info("Model %s (%s)", spec.name, spec.family)
        if run_tuning:
            tuned = tune(spec, X_train, y_train, cv=cv, fast=fast)
            saved[spec.name] = tuned.best_params
        else:
            tuned = _tuned_from_saved(spec, saved, params_path)
        results.append(_evaluate(tuned, X_train, y_train, X_test, y_test, cv))

    if run_tuning:
        with open(params_path, "w") as f:
            json.dump(saved, f, indent=2)
    _write_tables(results, results_path)
    return results

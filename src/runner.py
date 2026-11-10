"""Model runner executing the full comparison pipeline."""

import json
import logging
from pathlib import Path
from typing import Any, List, Union

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.contracts import ModelResult, ModelSpec, validate_spec
from src.metrics import alert_cutoff, flagged_share, precision_at_budget, recall_at_budget
from src.stats import bootstrap_ci
from src.tuning import TunedModel, fit_final, oof_scores, score, tune

logger = logging.getLogger(__name__)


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
    """Run model comparison across all specs with evaluation and persistence.

    Args:
        specs: List of model specifications.
        X_train: Training features.
        y_train: Training targets.
        X_test: Test features.
        y_test: Test targets.
        cv: Cross-validation splitter.
        fast: Whether to use fast_param_grid.
        run_tuning: Whether to run hyperparameter tuning or load cached parameters.
        results_dir: Output directory for cached parameters and evaluation CSVs.

    Returns:
        List of ModelResult objects in the same order as specs.
    """
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    best_params_file = results_path / "best_params.json"

    cached_params = {}
    if not run_tuning and best_params_file.exists():
        with open(best_params_file, "r") as f:
            cached_params = json.load(f)

    results: List[ModelResult] = []
    saved_params = dict(cached_params)

    for spec in specs:
        validate_spec(spec)
        logger.info("Evaluating model spec: %s (family: %s)", spec.name, spec.family)

        if run_tuning:
            logger.info("Tuning %s...", spec.name)
            tuned = tune(spec, X_train, y_train, cv=cv, fast=fast)
            best_params = tuned.best_params
            saved_params[spec.name] = best_params
        else:
            best_params = cached_params.get(spec.name, {})
            estimator = spec.build_pipeline().set_params(**best_params)
            tuned = TunedModel(
                spec=spec,
                best_params=best_params,
                best_cv_ap=float(np.nan),
                estimator=estimator,
            )

        logger.info("Computing out-of-fold scores for %s...", spec.name)
        oof = oof_scores(tuned, X_train, y_train, cv=cv)

        logger.info("Fitting final estimator on full training set for %s...", spec.name)
        fitted = fit_final(tuned, X_train, y_train)

        train_scores = score(spec, fitted, X_train)
        test_scores = score(spec, fitted, X_test)

        oof_ap = float(average_precision_score(y_train, oof))
        train_ap = float(average_precision_score(y_train, train_scores))
        test_ap = float(average_precision_score(y_test, test_scores))
        test_roc_auc = float(roc_auc_score(y_test, test_scores))

        cutoff = alert_cutoff(oof, budget=0.10)
        flagged = flagged_share(test_scores, cutoff)

        rec_10 = recall_at_budget(y_test, test_scores, 0.10)
        rec_10_ci = bootstrap_ci(
            lambda y_b, s_b: recall_at_budget(y_b, s_b, 0.10),
            y_test,
            test_scores,
            seed=0,
        )

        rec_5 = recall_at_budget(y_test, test_scores, 0.05)
        rec_5_ci = bootstrap_ci(
            lambda y_b, s_b: recall_at_budget(y_b, s_b, 0.05),
            y_test,
            test_scores,
            seed=0,
        )

        prec_10 = precision_at_budget(y_test, test_scores, 0.10)

        result = ModelResult(
            name=spec.name,
            family=spec.family,
            best_params=best_params,
            oof_ap=oof_ap,
            train_ap=train_ap,
            test_ap=test_ap,
            test_roc_auc=test_roc_auc,
            recall_10=rec_10,
            recall_10_ci=rec_10_ci,
            recall_5=rec_5,
            recall_5_ci=rec_5_ci,
            precision_10=prec_10,
            cutoff=cutoff,
            flagged_share=flagged,
            test_scores=test_scores,
        )
        results.append(result)

    if run_tuning:
        with open(best_params_file, "w") as f:
            json.dump(saved_params, f, indent=2)

    cv_summary_df = pd.DataFrame(
        [
            {
                "name": r.name,
                "family": r.family,
                "oof_ap": r.oof_ap,
                "train_ap": r.train_ap,
            }
            for r in results
        ]
    )
    cv_summary_df.to_csv(results_path / "cv_summary.csv", index=False)

    test_metrics_df = pd.DataFrame(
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
    test_metrics_df.to_csv(results_path / "test_metrics.csv", index=False)

    return results

"""Model comparison and success-criteria reporting helpers."""

import pandas as pd

from src.contracts import ModelResult

COMPARISON_COLUMNS = [
    "model",
    "family",
    "oof_ap",
    "train_ap",
    "test_ap",
    "test_roc_auc",
    "recall_10",
    "recall_10_lo",
    "recall_10_hi",
    "recall_5",
    "precision_10",
    "flagged_share",
]


def comparison_table(results: list[ModelResult]) -> pd.DataFrame:
    """Build a test-average-precision-sorted comparison table from model results."""
    rows = [
        {
            "model": result.name,
            "family": result.family,
            "oof_ap": result.oof_ap,
            "train_ap": result.train_ap,
            "test_ap": result.test_ap,
            "test_roc_auc": result.test_roc_auc,
            "recall_10": result.recall_10,
            "recall_10_lo": result.recall_10_ci[0],
            "recall_10_hi": result.recall_10_ci[1],
            "recall_5": result.recall_5,
            "precision_10": result.precision_10,
            "flagged_share": result.flagged_share,
        }
        for result in results
    ]
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS).sort_values("test_ap", ascending=False).reset_index(drop=True)


def check_success_criteria(table: pd.DataFrame) -> dict:
    """Check whether the best non-baseline model meets the project targets."""
    baselines = table.loc[table["family"] == "baseline"]
    models = table.loc[table["family"] != "baseline"]
    if baselines.empty:
        raise ValueError("table must include at least one baseline model")
    if models.empty:
        raise ValueError("table must include at least one non-baseline model")

    best = models.loc[models["test_ap"].idxmax()]
    baseline_best_ap = float(baselines["test_ap"].max())
    best_test_ap = float(best["test_ap"])
    best_recall_10 = float(best["recall_10"])
    best_recall_5 = float(best["recall_5"])
    return {
        "best_model": best["model"],
        "beats_baselines_ap": best_test_ap > baseline_best_ap,
        "recall10_ok": best_recall_10 >= 0.80,
        "recall5_ok": best_recall_5 >= 0.65,
        "best_test_ap": best_test_ap,
        "baseline_best_ap": baseline_best_ap,
        "best_recall_10": best_recall_10,
        "best_recall_5": best_recall_5,
    }

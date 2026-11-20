"""Model evaluation plots used by the notebook and report."""

from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.contracts import ModelResult
from src.metrics import recall_at_budget

# Okabe-Ito colours: every model stays visible on a white background and is distinguishable for colour-blind readers.
MODEL_COLORS = {
    "dummy": "#000000",
    "size_only_logreg": "#999999",
    "linear_svc": "#56B4E9",
    "logreg": "#E69F00",
    "gradient_boosting": "#0072B2",
    "knn": "#009E73",
    "random_forest": "#D55E00",
    "svc_rbf": "#CC79A7",
}
MODEL_LINESTYLES = {
    "dummy": "-",
    "size_only_logreg": "--",
    "linear_svc": (0, (3, 1, 1, 1, 1, 1)),  # dash, dot, dot
    "logreg": "-.",
    "gradient_boosting": "-",
    "knn": ":",
    "random_forest": "--",
    "svc_rbf": "-.",
}
SAVE_DPI = 150


def finish_figure(fig: Figure, save_to: Optional[Union[str, Path]]) -> Figure:
    """Tighten the layout and save the figure when a path is supplied."""
    fig.tight_layout()
    if save_to is not None:
        path = Path(save_to)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=SAVE_DPI)
    return fig


def plot_pr_curves(
    results: Sequence[ModelResult],
    y_test: pd.Series,
    save_to: Optional[Union[str, Path]] = None,
) -> Figure:
    """Plot test-set precision-recall curves with each model's average precision."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for result in results:
        precision, recall, _ = precision_recall_curve(y_test, result.test_scores)
        ap = average_precision_score(y_test, result.test_scores)
        ax.plot(
            recall,
            precision,
            color=MODEL_COLORS[result.name],
            linestyle=MODEL_LINESTYLES[result.name],
            label=f"{result.name} (AP={ap:.3f})",
        )
    ax.axhline(np.mean(y_test), color="#555555", linestyle="--", label="Prevalence")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curves")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.4)
    return finish_figure(fig, save_to)


def plot_roc_curves(
    results: Sequence[ModelResult],
    y_test: pd.Series,
    save_to: Optional[Union[str, Path]] = None,
) -> Figure:
    """Plot test-set ROC curves with each model's ROC AUC."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for result in results:
        false_positive_rate, true_positive_rate, _ = roc_curve(y_test, result.test_scores)
        auc = roc_auc_score(y_test, result.test_scores)
        ax.plot(
            false_positive_rate,
            true_positive_rate,
            color=MODEL_COLORS[result.name],
            linestyle=MODEL_LINESTYLES[result.name],
            label=f"{result.name} (AUC={auc:.3f})",
        )
    ax.plot([0, 1], [0, 1], color="#555555", linestyle="--", label="Random")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.4)
    return finish_figure(fig, save_to)


def plot_recall_vs_budget(
    results: Sequence[ModelResult],
    y_test: pd.Series,
    budgets: Optional[Sequence[float]] = None,
    save_to: Optional[Union[str, Path]] = None,
) -> Figure:
    """Plot test recall across alert budgets, with guides at 5% and 10%."""
    if budgets is None:
        budgets = np.arange(0.01, 0.31, 0.01)
    budgets = np.asarray(budgets)
    if np.any((budgets < 0) | (budgets > 1)):
        raise ValueError("budgets must be between 0 and 1")

    fig, ax = plt.subplots(figsize=(7, 5))
    for result in results:
        recalls = [recall_at_budget(y_test, result.test_scores, budget) for budget in budgets]
        ax.plot(
            budgets,
            recalls,
            color=MODEL_COLORS[result.name],
            linestyle=MODEL_LINESTYLES[result.name],
            label=result.name,
        )
    ax.axvline(0.05, color="#555555", linestyle="--", linewidth=1)
    ax.axvline(0.10, color="#555555", linestyle="--", linewidth=1)
    ax.set_xlim(0, max(0.30, float(budgets.max(initial=0))))
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Share of Fires Flagged")
    ax.set_ylabel("Recall of Large Fires")
    ax.set_title("Recall at Alert Budgets")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.4)
    return finish_figure(fig, save_to)


def plot_confusion_matrix(
    y_test: pd.Series,
    test_scores: np.ndarray,
    cutoff: float,
    title: str,
    save_to: Optional[Union[str, Path]] = None,
) -> Figure:
    """Plot the four confusion-matrix counts for a score cutoff."""
    predictions = np.asarray(test_scores) >= cutoff
    counts = confusion_matrix(y_test, predictions, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(counts, cmap="Blues")
    labels = [["TN", "FP"], ["FN", "TP"]]
    for row in range(2):
        for column in range(2):
            ax.text(
                column,
                row,
                f"{labels[row][column]}\n{counts[row, column]}",
                ha="center",
                va="center",
                color="white" if counts[row, column] > counts.max() / 2 else "black",
                fontsize=12,
            )
    ax.set_xticks([0, 1], ["Small", "Large"])
    ax.set_yticks([0, 1], ["Small", "Large"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, label="Fire count")
    return finish_figure(fig, save_to)


def plot_cv_vs_test_ap(
    results: Sequence[ModelResult],
    save_to: Optional[Union[str, Path]] = None,
) -> Figure:
    """Plot grouped out-of-fold and test average precision bars for every model."""
    positions = np.arange(len(results))
    width = 0.38
    fig, ax = plt.subplots(figsize=(9, 5))
    for index, result in enumerate(results):
        color = MODEL_COLORS[result.name]
        ax.bar(positions[index] - width / 2, result.oof_ap, width, color=color, alpha=0.55)
        ax.bar(positions[index] + width / 2, result.test_ap, width, color=color)
    ax.set_xticks(positions, [result.name for result in results], rotation=30, ha="right")
    ax.set_ylabel("Average Precision (AP)")
    ax.set_title("Out-of-Fold vs Test Average Precision")
    # Neutral swatches: the bars take each model's colour, so the legend must not borrow the first model's.
    ax.legend(
        handles=[Patch(color="#777777", alpha=0.55, label="Out-of-fold AP"), Patch(color="#777777", label="Test AP")]
    )
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    return finish_figure(fig, save_to)


def plot_permutation_importance(
    table: pd.DataFrame,
    save_to: Optional[Union[str, Path]] = None,
    top_n: int = 10,
) -> Figure:
    """Plot the largest permutation importances with their standard deviations."""
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    top = table.sort_values("importance_mean", ascending=False, kind="mergesort").head(top_n)
    fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(top))))
    ax.barh(
        top["feature"],
        top["importance_mean"],
        xerr=top["importance_std"],
        color="#0072B2",
        capsize=3,
    )
    ax.invert_yaxis()
    ax.set_xlabel("Decrease in Average Precision")
    ax.set_ylabel("Feature")
    ax.set_title("Permutation Importance")
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    return finish_figure(fig, save_to)


def plot_coefficients(
    table: pd.DataFrame,
    save_to: Optional[Union[str, Path]] = None,
    top_n: int = 10,
) -> Figure:
    """Plot the largest model coefficients (by absolute size), coloured by sign.

    ``table`` needs the columns ``feature`` and ``coefficient``, for example from ``explain_logreg``. Numeric inputs are
    standardised, so a coefficient is the change in log-odds for a one-standard-deviation increase.
    """
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    top = table.reindex(table["coefficient"].abs().sort_values(ascending=False).index).head(top_n)
    top = top.sort_values("coefficient")
    fig, ax = plt.subplots(figsize=(8, max(4, 0.4 * len(top))))
    ax.barh(
        top["feature"],
        top["coefficient"],
        color=["#0072B2" if value > 0 else "#D55E00" for value in top["coefficient"]],
    )
    ax.axvline(0, color="#555555", linewidth=1)
    ax.set_xlabel("Coefficient (change in log-odds)")
    ax.set_ylabel("Feature")
    ax.set_title("Logistic Regression: Largest Coefficients")
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    return finish_figure(fig, save_to)

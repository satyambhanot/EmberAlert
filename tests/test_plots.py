import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_hex, to_rgb

from src.contracts import ModelResult
from src.plots import (
    MODEL_COLORS,
    plot_coefficients,
    plot_confusion_matrix,
    plot_cv_vs_test_ap,
    plot_permutation_importance,
    plot_pr_curves,
    plot_recall_vs_budget,
    plot_roc_curves,
)
from src.registry import discover_specs


def _results():
    y_test = pd.Series([1, 1, 0, 0, 1, 0])
    scores = [
        np.array([0.9, 0.4, 0.8, 0.2, 0.3, 0.1]),
        np.array([0.8, 0.7, 0.6, 0.2, 0.3, 0.1]),
        np.array([0.9, 0.8, 0.4, 0.3, 0.2, 0.1]),
    ]
    results = [
        ModelResult(
            name=name,
            family=family,
            best_params={},
            oof_ap=0.6 - index * 0.1,
            train_ap=0.7 - index * 0.1,
            test_ap=0.65 - index * 0.1,
            test_roc_auc=0.8,
            recall_10=0.5,
            recall_10_ci=(0.2, 0.8),
            recall_5=0.3,
            recall_5_ci=(0.1, 0.5),
            precision_10=0.5,
            cutoff=0.5,
            flagged_share=0.1,
            test_scores=score,
        )
        for index, (name, family, score) in enumerate(
            zip(["dummy", "logreg", "gradient_boosting"], ["baseline", "linear", "non-linear"], scores, strict=True)
        )
    ]
    return y_test, results


def test_model_colors_are_dark_enough_to_see_on_white():
    for name, color in MODEL_COLORS.items():
        red, green, blue = to_rgb(color)
        brightness = 0.299 * red + 0.587 * green + 0.114 * blue
        assert brightness < 0.75, f"{name} is too light to read on a white background"


def test_model_colors_cover_specs_and_are_distinct():
    model_names = {spec.name for spec in discover_specs()}

    assert model_names == set(MODEL_COLORS)
    assert len(set(MODEL_COLORS.values())) == len(MODEL_COLORS)


@pytest.mark.parametrize(
    ("plot", "line_count", "legend_count"),
    [
        (plot_pr_curves, 4, 4),
        (plot_roc_curves, 4, 4),
    ],
)
def test_curves_include_reference_and_model_legends(plot, line_count, legend_count, tmp_path):
    y_test, results = _results()
    fig = plot(y_test=y_test, results=results, save_to=tmp_path / "curves.png")

    assert len(fig.axes[0].lines) == line_count
    assert len(fig.axes[0].get_legend().get_texts()) == legend_count
    assert fig.axes[0].get_xlabel()
    assert fig.axes[0].get_ylabel()
    assert (tmp_path / "curves.png").stat().st_size > 0
    plt.close(fig)


def test_recall_vs_budget_is_monotone_and_marks_budget_guides():
    y_test, results = _results()
    fig = plot_recall_vs_budget(results, y_test)
    ax = fig.axes[0]

    assert len(ax.lines) == len(results) + 2
    assert [line.get_xdata()[0] for line in ax.lines[-2:]] == pytest.approx([0.05, 0.10])
    assert all(np.diff(line.get_ydata()).min() >= 0 for line in ax.lines[: len(results)])
    plt.close(fig)


def test_confusion_matrix_shows_all_four_counts():
    y_test = pd.Series([1, 1, 0, 0, 0, 0])
    scores = np.array([0.9, 0.4, 0.8, 0.2, 0.1, 0.05])
    fig = plot_confusion_matrix(y_test, scores, 0.5, "Best model")

    texts = fig.axes[0].texts
    assert [text.get_text() for text in texts] == ["TN\n3", "FP\n1", "FN\n1", "TP\n1"]
    # The darkest cell (TN) needs white text; light cells keep black text.
    assert [text.get_color() for text in texts] == ["white", "black", "black", "black"]
    plt.close(fig)


def test_cv_vs_test_plot_has_two_bars_per_model():
    _, results = _results()
    fig = plot_cv_vs_test_ap(results)

    assert len(fig.axes[0].patches) == 2 * len(results)
    plt.close(fig)


def test_permutation_importance_orders_and_limits_bars():
    table = pd.DataFrame(
        {
            "feature": ["small", "large", "middle"],
            "importance_mean": [0.01, 0.2, 0.05],
            "importance_std": [0.001, 0.02, 0.005],
        }
    )
    fig = plot_permutation_importance(table, top_n=2)

    assert [tick.get_text() for tick in fig.axes[0].get_yticklabels()] == ["large", "middle"]
    plt.close(fig)


def test_plot_rejects_invalid_budget():
    y_test, results = _results()

    with pytest.raises(ValueError, match="between 0 and 1"):
        plot_recall_vs_budget(results, y_test, budgets=[0.1, 1.1])


def test_coefficient_plot_keeps_the_largest_by_absolute_size_and_colors_by_sign():
    table = pd.DataFrame({"feature": ["a", "b", "c", "d"], "coefficient": [0.1, -2.0, 1.5, 0.3]})

    fig = plot_coefficients(table, top_n=3)

    ax = fig.axes[0]
    # The three largest by absolute size, drawn from the most negative up to the most positive.
    assert [label.get_text() for label in ax.get_yticklabels()] == ["b", "d", "c"]
    assert [bar.get_width() for bar in ax.patches] == [-2.0, 0.3, 1.5]
    assert to_hex(ax.patches[0].get_facecolor()) != to_hex(ax.patches[1].get_facecolor())
    plt.close(fig)


def test_coefficient_plot_rejects_a_non_positive_top_n():
    with pytest.raises(ValueError):
        plot_coefficients(pd.DataFrame({"feature": ["a"], "coefficient": [1.0]}), top_n=0)


def test_permutation_plot_rejects_a_non_positive_top_n():
    table = pd.DataFrame({"feature": ["a"], "importance_mean": [0.1], "importance_std": [0.01]})
    with pytest.raises(ValueError, match="top_n"):
        plot_permutation_importance(table, top_n=0)

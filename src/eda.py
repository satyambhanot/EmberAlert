"""Plots and tables for the data exploration, called from the notebook.

Every plot function returns a ``Figure`` and takes ``save_to``: a path (saved at 150 dpi) or ``None``.
"""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

SIZE_CLASSES = ["A", "B", "C", "D", "E"]
SAVE_DPI = 150


def _finish(fig, save_to):
    """Tighten the layout and save the figure if a path was given."""
    fig.tight_layout()
    if save_to is not None:
        fig.savefig(save_to, dpi=SAVE_DPI)
    return fig


def class_balance_table(raw):
    """Count and share of fires in each size class, A to E."""
    counts = raw["SIZE_CLASS"].value_counts().reindex(SIZE_CLASSES, fill_value=0)
    return pd.DataFrame({"count": counts, "share": counts / counts.sum()})


def plot_missing_values(X, save_to=None):
    """Horizontal bars of the percentage missing, for the features that have any."""
    missing = X.isna().mean().sort_values(ascending=False)
    missing = missing[missing > 0] * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    missing.plot.barh(ax=ax)
    ax.set_xlabel("% missing")
    ax.set_title("Missing values by feature")
    ax.invert_yaxis()
    return _finish(fig, save_to)


def plot_large_rate_by_category(X, y, columns, save_to=None):
    """One bar chart per column: the percentage of large fires in each category.

    Missing values get their own "missing" bar, as they do in the models. Each label shows how many fires the bar is
    based on, because a rate from a handful of fires means little. The dashed line is the rate over all fires.
    """
    fig, axes = plt.subplots(1, len(columns), figsize=(5 * len(columns), 4.5), squeeze=False)
    overall_rate = y.mean() * 100
    for ax, col in zip(axes[0], columns):
        groups = y.groupby(X[col].fillna("missing"))
        table = pd.DataFrame({"rate": groups.mean() * 100, "n": groups.size()}).sort_values("rate", ascending=False)
        ax.bar(range(len(table)), table["rate"])
        ax.set_xticks(range(len(table)), [f"{name} (n={n:,})" for name, n in zip(table.index, table["n"])], rotation=90)
        ax.axhline(overall_rate, color="#555555", linestyle="--", linewidth=1, label=f"all fires ({overall_rate:.1f}%)")
        ax.set_title(f"Large-fire rate by {col}")
        ax.set_ylabel("% large")
        ax.legend()
    return _finish(fig, save_to)


def plot_numeric_by_class(X, y, columns, save_to=None):
    """One box plot per column, small versus large fires, without outlier points."""
    fig, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 3.5), squeeze=False)
    for ax, col in zip(axes[0], columns):
        sns.boxplot(x=y, y=X[col], ax=ax, showfliers=False)
        ax.set_xticks([0, 1], ["small", "large"])
        ax.set_xlabel("")
        ax.set_title(col)
    return _finish(fig, save_to)

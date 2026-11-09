"""Exploratory data analysis helpers used by the notebook and the video.

Each plot function returns a ``matplotlib.figure.Figure`` and takes ``save_to``: a file path, or ``None`` to skip
saving. When a path is given the figure is saved at 150 dpi. The notebook only calls these functions, so its cells stay
short.

Typical use::

    from src.eda import class_balance_table, plot_missing_values
    class_balance_table(raw)
    plot_missing_values(X, save_to="figures/missing_values.png")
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
    """Count the fires in each size class and their share of all fires.

    Args:
        raw: DataFrame from ``load_raw_data`` with a ``SIZE_CLASS`` column.

    Returns:
        DataFrame indexed by size class A to E with columns ``count`` and ``share`` (shares add up to 1).
    """
    counts = raw["SIZE_CLASS"].value_counts().reindex(SIZE_CLASSES, fill_value=0)
    return pd.DataFrame({"count": counts, "share": counts / counts.sum()})


def plot_missing_values(X, save_to=None):
    """Draw horizontal bars of the percentage of missing values for every feature that has any.

    Args:
        X: Feature DataFrame from ``build_features``.
        save_to: Optional path; the figure is saved there at 150 dpi.

    Returns:
        The matplotlib Figure.
    """
    missing = X.isna().mean().sort_values(ascending=False)
    missing = missing[missing > 0] * 100
    fig, ax = plt.subplots(figsize=(6, 4))
    missing.plot.barh(ax=ax)
    ax.set_xlabel("% missing")
    ax.set_title("Missing values by feature")
    ax.invert_yaxis()
    return _finish(fig, save_to)


def plot_large_rate_by_category(X, y, columns, save_to=None):
    """Draw one bar chart per column showing the percentage of large fires in each category.

    Args:
        X: Feature DataFrame.
        y: Binary target aligned with ``X`` (1 = large fire).
        columns: Names of the categorical columns to plot.
        save_to: Optional path; the figure is saved there at 150 dpi.

    Returns:
        The matplotlib Figure with one axes per column.
    """
    fig, axes = plt.subplots(1, len(columns), figsize=(5 * len(columns), 4), squeeze=False)
    data = X.assign(large=y)
    for ax, col in zip(axes[0], columns):
        rate = data.groupby(col)["large"].mean().sort_values(ascending=False) * 100
        rate.plot.bar(ax=ax)
        ax.set_title(f"Large-fire rate by {col}")
        ax.set_ylabel("% large")
        ax.set_xlabel("")
    return _finish(fig, save_to)


def plot_numeric_by_class(X, y, columns, save_to=None):
    """Draw one box plot per column comparing small and large fires, without outlier points.

    Args:
        X: Feature DataFrame.
        y: Binary target aligned with ``X`` (1 = large fire).
        columns: Names of the numeric columns to plot.
        save_to: Optional path; the figure is saved there at 150 dpi.

    Returns:
        The matplotlib Figure with one axes per column.
    """
    fig, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 3.5), squeeze=False)
    for ax, col in zip(axes[0], columns):
        sns.boxplot(x=y, y=X[col], ax=ax, showfliers=False)
        ax.set_xticks([0, 1], ["small", "large"])
        ax.set_xlabel("")
        ax.set_title(col)
    return _finish(fig, save_to)

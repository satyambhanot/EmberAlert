import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest

from src.eda import (
    class_balance_table,
    plot_large_rate_by_category,
    plot_missing_values,
    plot_numeric_by_class,
)
from src.features import build_features, make_target


@pytest.fixture(scope="module")
def full_xy(raw_full):
    return build_features(raw_full), make_target(raw_full)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_missing_plot_has_one_bar_per_feature_with_nan(full_xy):
    X, _ = full_xy
    fig = plot_missing_values(X)
    assert len(fig.axes[0].patches) == 10


def test_save_writes_a_png(full_xy, tmp_path):
    X, _ = full_xy
    path = tmp_path / "a.png"
    plot_missing_values(X, save_to=path)
    assert path.exists() and path.stat().st_size > 0


def test_category_plot_has_one_axes_per_column(full_xy):
    X, y = full_xy
    fig = plot_large_rate_by_category(X, y, columns=["fire_origin", "fuel_type", "fire_type"])
    assert len(fig.axes) == 3


def test_category_plot_with_a_single_column(full_xy):
    X, y = full_xy
    assert len(plot_large_rate_by_category(X, y, columns=["fire_origin"]).axes) == 1


def test_category_plot_labels_show_fire_counts_and_a_missing_bar(full_xy):
    X, y = full_xy
    fig = plot_large_rate_by_category(X, y, columns=["fire_type"])
    labels = [tick.get_text() for tick in fig.axes[0].get_xticklabels()]
    assert "Crown (n=1,151)" in labels
    assert "missing (n=2,651)" in labels


def test_numeric_plot_has_one_axes_per_column(full_xy):
    X, y = full_xy
    columns = ["relative_humidity", "wind_speed_kmh", "temperature_c", "log_assessment_ha"]
    assert len(plot_numeric_by_class(X, y, columns=columns).axes) == 4


def test_class_balance_table(raw_full):
    table = class_balance_table(raw_full)
    assert table["count"].tolist() == [18280, 7272, 1344, 407, 525]
    assert list(table.index) == ["A", "B", "C", "D", "E"]
    assert table["share"].sum() == pytest.approx(1.0)

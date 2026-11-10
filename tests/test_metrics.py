import numpy as np
import pandas as pd
import pytest

from src.metrics import alert_cutoff, flagged_share, precision_at_budget, recall_at_budget

Y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0])
SCORE = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])


def test_recall_at_budget():
    assert recall_at_budget(Y, SCORE, 0.2) == pytest.approx(0.5)


def test_recall_with_a_bigger_budget():
    assert recall_at_budget(Y, SCORE, 0.3) == pytest.approx(1.0)


def test_ties_are_broken_by_row_order():
    y = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    score = np.full(10, 0.5)
    assert recall_at_budget(y, score, 0.1) == pytest.approx(0.5)


def test_number_of_flagged_rows_uses_python_rounding():
    y = np.zeros(25)
    y[0] = 1
    score = np.arange(25)[::-1].astype(float)
    assert precision_at_budget(y, score, 0.10) == pytest.approx(0.5)  # 2 rows flagged, 1 is large


def test_precision_at_budget():
    assert precision_at_budget(Y, SCORE, 0.2) == pytest.approx(0.5)


def test_precision_is_zero_when_nothing_is_flagged():
    assert precision_at_budget(Y, SCORE, 0.0) == 0.0


def test_alert_cutoff():
    assert alert_cutoff(np.arange(100) / 100, budget=0.10) == pytest.approx(0.891, abs=1e-9)


def test_flagged_share():
    assert flagged_share(np.arange(100) / 100, 0.891) == pytest.approx(0.10)


def test_constant_scores_flag_everything():
    score = np.full(50, 0.3)
    cutoff = alert_cutoff(score, budget=0.1)
    assert cutoff == pytest.approx(0.3)
    assert flagged_share(score, cutoff) == 1.0


def test_series_input_matches_numpy_input():
    y_series, score_series = pd.Series(Y), pd.Series(SCORE)
    assert recall_at_budget(y_series, score_series, 0.2) == recall_at_budget(Y, SCORE, 0.2)
    assert precision_at_budget(y_series, score_series, 0.2) == precision_at_budget(Y, SCORE, 0.2)


def test_matches_the_baseline_check_script_definition():
    """The proposal numbers come from scripts/baseline_check.py: same tie rule, same rounding."""
    rng = np.random.default_rng(0)
    y = pd.Series(rng.binomial(1, 0.1, size=500))
    score = pd.Series(np.round(rng.random(500), 1))  # many ties
    n_flag = round(0.1 * len(y))
    order = np.argsort(-score.to_numpy(), kind="stable")
    expected = y.to_numpy()[order[:n_flag]].sum() / y.sum()
    assert recall_at_budget(y, score, 0.1) == pytest.approx(expected)

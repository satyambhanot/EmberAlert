import numpy as np
import pandas as pd
import pytest

from src.metrics import recall_at_budget


def test_recall_at_budget_accepts_series_and_breaks_ties_by_row_order():
    y = pd.Series([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    score = np.full(10, 0.5)

    assert recall_at_budget(y, score, 0.1) == pytest.approx(0.5)


def test_recall_at_budget_uses_python_rounding():
    y = np.array([0, 1, 1] + [0] * 22)
    score = np.arange(25, 0, -1)

    assert recall_at_budget(y, score, 0.1) == pytest.approx(0.5)

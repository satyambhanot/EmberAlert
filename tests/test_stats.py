import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from src.stats import bootstrap_ci


def test_bootstrap_ci_for_perfect_classifier():
    y = np.array([1] * 50 + [0] * 50)

    assert bootstrap_ci(average_precision_score, y, y) == (1.0, 1.0)


def test_bootstrap_ci_contains_metric_and_has_positive_width():
    rng = np.random.default_rng(42)
    y = rng.binomial(1, 0.3, size=1000)
    score = 0.7 * y + rng.random(len(y))
    metric = average_precision_score(y, score)

    lower, upper = bootstrap_ci(average_precision_score, y, score, seed=0)

    assert lower <= metric <= upper
    assert upper - lower > 0


def test_bootstrap_ci_is_deterministic_for_seed():
    rng = np.random.default_rng(42)
    y = rng.binomial(1, 0.3, size=500)
    score = rng.random(len(y))

    first = bootstrap_ci(average_precision_score, y, score, seed=0)
    second = bootstrap_ci(average_precision_score, y, score, seed=0)
    different_seed = bootstrap_ci(average_precision_score, y, score, seed=1)

    assert first == second
    assert first != different_seed


def test_bootstrap_ci_is_wider_for_smaller_sample():
    rng = np.random.default_rng(42)
    y = rng.binomial(1, 0.3, size=4000)
    score = 0.7 * y + rng.random(len(y))

    large_interval = bootstrap_ci(average_precision_score, y, score, seed=0)
    small_interval = bootstrap_ci(average_precision_score, y[:400], score[:400], seed=0)

    assert small_interval[1] - small_interval[0] > large_interval[1] - large_interval[0]


def test_bootstrap_ci_skips_resamples_without_positives():
    y = np.array([1] + [0] * 99)
    score = np.linspace(1, 0, len(y))

    lower, upper = bootstrap_ci(average_precision_score, y, score, seed=0)

    assert np.isfinite(lower)
    assert np.isfinite(upper)
    assert lower <= upper


def test_bootstrap_ci_rejects_input_without_positives():
    with pytest.raises(ValueError, match="positive target"):
        bootstrap_ci(average_precision_score, np.zeros(10), np.zeros(10))


@pytest.mark.parametrize(
    ("kwargs", "y", "score", "message"),
    [
        ({}, [1, 0, 1], [0.1, 0.2], "equal length"),
        ({}, [0, 0, 0], [0.1, 0.2, 0.3], "positive"),
        ({"n_boot": 0}, [1, 0, 1], [0.1, 0.2, 0.3], "n_boot"),
        ({"alpha": 1.5}, [1, 0, 1], [0.1, 0.2, 0.3], "alpha"),
    ],
)
def test_bootstrap_ci_rejects_bad_input(kwargs, y, score, message):
    with pytest.raises(ValueError, match=message):
        bootstrap_ci(average_precision_score, y, score, **kwargs)

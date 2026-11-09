"""Shared pytest fixtures.

Unit tests use ``wildfire_sample`` (3,000 rows, 100 large fires), never the full data. Tests that need the
full data are marked ``@pytest.mark.integration``.
"""

import pytest
from sklearn.model_selection import train_test_split

from src.features import build_features, load_raw_data, make_target


@pytest.fixture(scope="session")
def raw_full():
    """The full raw dataset as loaded from ``data/`` (27,828 rows)."""
    return load_raw_data()


@pytest.fixture(scope="session")
def wildfire_sample(raw_full):
    """A stratified ``(X, y)`` sample: 3,000 rows of which 100 are large fires."""
    X = build_features(raw_full)
    y = make_target(raw_full)
    X_sample, _, y_sample, _ = train_test_split(X, y, train_size=3000, stratify=y, random_state=0)
    return X_sample, y_sample

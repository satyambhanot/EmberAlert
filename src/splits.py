"""Seeds and splitters shared by every model, so all models see the same rows and folds."""

from sklearn.model_selection import StratifiedKFold, train_test_split

RANDOM_STATE = 0
TEST_SIZE = 0.2
N_SPLITS = 5
LAST_TRAIN_YEAR = 2021


def stratified_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Stratified train/test split (80/20 by default, seed 0).

    Returns ``X_train, X_test, y_train, y_test``.
    """
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def make_cv(n_splits=N_SPLITS, random_state=RANDOM_STATE):
    """Shuffled 5-fold ``StratifiedKFold`` (seed 0), used for tuning and out-of-fold scores."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def chronological_split(raw, last_train_year=LAST_TRAIN_YEAR):
    """Boolean masks ``(train, test)`` by year: fires up to ``last_train_year`` train, later ones test.

    By default that is 2006 to 2021 against 2022 to 2025. Big fire seasons cluster in time, so a random split can
    put one season in both sets. The masks line up with the rows of ``raw``.
    """
    train = raw["YEAR"] <= last_train_year
    return train, ~train

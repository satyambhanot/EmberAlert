"""Seeds and splitters shared by every model.

Nobody hard-codes a seed or a split size. Everything that needs a train/test split or cross-validation folds
imports it from here, so all models see exactly the same rows and the same folds.

Typical use::

    from src.splits import make_cv, stratified_split
    X_train, X_test, y_train, y_test = stratified_split(X, y)
    cv = make_cv()
"""

from sklearn.model_selection import StratifiedKFold, train_test_split

RANDOM_STATE = 0
TEST_SIZE = 0.2
N_SPLITS = 5


def stratified_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Split features and target into train and test sets, keeping the share of large fires equal in both.

    This is ``sklearn.model_selection.train_test_split`` with ``stratify=y``. With the defaults the split is
    80% train and 20% test, shuffled with seed ``RANDOM_STATE`` (0), so repeated calls give the same rows.

    Args:
        X: Feature DataFrame.
        y: Target Series aligned with ``X``.
        test_size: Share of rows that go to the test set.
        random_state: Seed for the shuffle.

    Returns:
        Tuple ``(X_train, X_test, y_train, y_test)``.
    """
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)


def make_cv(n_splits=N_SPLITS, random_state=RANDOM_STATE):
    """Build the cross-validation splitter used for tuning and out-of-fold scores.

    Args:
        n_splits: Number of folds.
        random_state: Seed for the shuffle (0 by default).

    Returns:
        A shuffled ``StratifiedKFold`` with ``n_splits`` folds.
    """
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from src.features import build_features, make_target
from src.splits import chronological_split, make_cv, stratified_split


@pytest.fixture(scope="module")
def full_xy(raw_full):
    return build_features(raw_full), make_target(raw_full)


@pytest.mark.integration
def test_split_sizes_on_real_data(full_xy):
    X, y = full_xy
    X_tr, X_te, y_tr, y_te = stratified_split(X, y)
    assert (len(X_tr), int(y_tr.sum())) == (22262, 746)
    assert (len(X_te), int(y_te.sum())) == (5566, 186)


def test_split_is_reproducible(wildfire_sample):
    X, y = wildfire_sample
    first = stratified_split(X, y)
    second = stratified_split(X, y)
    assert first[1].index.equals(second[1].index)
    other = stratified_split(X, y, random_state=1)
    assert not first[1].index.equals(other[1].index)


def test_train_and_test_do_not_overlap(wildfire_sample):
    X, y = wildfire_sample
    X_tr, X_te, _, _ = stratified_split(X, y)
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert len(X_tr) + len(X_te) == len(X)
    assert pd.Index(X_tr.index).union(X_te.index).equals(pd.Index(X.index).sort_values())


def test_make_cv_settings():
    cv = make_cv()
    assert isinstance(cv, StratifiedKFold)
    assert cv.n_splits == 5
    assert cv.shuffle is True
    assert cv.random_state == 0


def test_every_validation_fold_has_20_large_fires(wildfire_sample):
    X, y = wildfire_sample
    for _, val_idx in make_cv().split(X, y):
        assert int(y.iloc[val_idx].sum()) == 20


@pytest.mark.integration
def test_chronological_split_sizes(raw_full):
    train, test = chronological_split(raw_full)
    y = make_target(raw_full)
    assert (int(train.sum()), int(y[train].sum())) == (22913, 627)
    assert (int(test.sum()), int(y[test].sum())) == (4915, 305)


def test_chronological_split_is_ordered_and_disjoint(raw_full):
    train, test = chronological_split(raw_full)
    assert raw_full.loc[train, "YEAR"].max() == 2021
    assert raw_full.loc[test, "YEAR"].min() == 2022
    assert not (train & test).any()
    assert (train | test).all()


def test_chronological_split_respects_the_cutoff_argument(raw_full):
    train, _ = chronological_split(raw_full, last_train_year=2015)
    assert raw_full.loc[train, "YEAR"].max() == 2015

from src.features import LEAKAGE_COLUMNS, UNUSED_COLUMNS, USED_RAW_COLUMNS, build_features


def test_raw_columns_partition(raw_full):
    leakage, unused, used = set(LEAKAGE_COLUMNS), set(UNUSED_COLUMNS), set(USED_RAW_COLUMNS)
    assert (len(leakage), len(unused), len(used)) == (24, 8, 18)
    assert leakage.isdisjoint(unused)
    assert leakage.isdisjoint(used)
    assert unused.isdisjoint(used)
    assert leakage | unused | used == set(raw_full.columns)


def test_build_features_shape_unchanged(raw_full):
    assert build_features(raw_full).shape == (27828, 19)


def test_features_contain_no_leakage_column(raw_full):
    assert set(build_features(raw_full).columns).isdisjoint(LEAKAGE_COLUMNS)

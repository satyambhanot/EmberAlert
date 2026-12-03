import numpy as np
import pandas as pd
import pytest

from src.features import (
    CATEGORICAL_FEATURES,
    LEAKAGE_COLUMNS,
    NUMERIC_FEATURES,
    UNUSED_COLUMNS,
    USED_RAW_COLUMNS,
    build_features,
    build_preprocessor,
    make_target,
)


def _raw_frame(**overrides):
    """Three plausible rows with the 17 raw columns that feed build_features; override what a test cares about."""
    data = {
        "FIRE_NUMBER": ["CWF001", "EWF002", "MWF003"],
        "FIRE_ORIGIN": ["Provincial Land", "Private Land", "Provincial Land"],
        "DETECTION_AGENT_TYPE": ["LKT", "AIR", "GRP"],
        "FUEL_TYPE": ["C2", "M1", "O1a"],
        "WEATHER_CONDITIONS_OVER_FIRE": ["Clear", "Cloudy", "Clear"],
        "FIRE_TYPE": ["Surface", "Ground", "Crown"],
        "FIRE_POSITION_ON_SLOPE": ["Flat", "Upper 1/3", "Flat"],
        "WIND_DIRECTION": ["N", "SW", "E"],
        "REPORTED_DATE": ["2015-05-09 14:30", "2016-06-10 09:00", "2017-07-11 23:15"],
        "ASSESSMENT_DATETIME": ["2015-05-09 15:00", "2016-06-10 09:45", "2017-07-12 00:15"],
        "FIRE_SPREAD_RATE": [1.0, 2.5, 0.0],
        "TEMPERATURE": [20.0, 25.5, 18.0],
        "RELATIVE_HUMIDITY": [30.0, 40.0, 55.0],
        "WIND_SPEED": [10.0, 5.0, 0.0],
        "LATITUDE": [51.0, 53.5, 56.2],
        "LONGITUDE": [-114.0, -116.5, -118.0],
        "ASSESSMENT_HECTARES": [0.1, 1.5, 12.0],
    }
    data.update(overrides)
    return pd.DataFrame(data)[USED_RAW_COLUMNS]


def test_raw_columns_partition(raw_full):
    leakage, unused, used = set(LEAKAGE_COLUMNS), set(UNUSED_COLUMNS), set(USED_RAW_COLUMNS)
    assert (len(leakage), len(unused), len(used)) == (24, 9, 17)
    assert leakage.isdisjoint(unused)
    assert leakage.isdisjoint(used)
    assert unused.isdisjoint(used)
    assert leakage | unused | used == set(raw_full.columns)


def test_build_features_shape_unchanged(raw_full):
    assert build_features(raw_full).shape == (27828, 18)


def test_features_contain_no_leakage_column(raw_full):
    assert set(build_features(raw_full).columns).isdisjoint(LEAKAGE_COLUMNS)


def test_frame_helper_has_the_17_raw_columns():
    assert list(_raw_frame().columns) == USED_RAW_COLUMNS


def test_columns_and_order():
    X = build_features(_raw_frame())
    assert list(X.columns) == CATEGORICAL_FEATURES + NUMERIC_FEATURES
    assert X.shape[1] == 18


def test_forest_area_is_first_letter_of_fire_number():
    X = build_features(_raw_frame(FIRE_NUMBER=["CWF001", "MWF123", "PWF009"]))
    assert X["forest_area"].tolist() == ["C", "M", "P"]


def test_cause_group_is_not_a_feature():
    X = build_features(_raw_frame())
    assert "cause_group" not in X.columns
    assert "GENERAL_CAUSE" in UNUSED_COLUMNS


def test_whitespace_is_stripped_and_blank_becomes_nan():
    X = build_features(_raw_frame(FIRE_TYPE=["   Surface", "  ", "Crown"]))
    assert X["fire_type"].iloc[0] == "Surface"
    assert pd.isna(X["fire_type"].iloc[1])
    assert X["fire_type"].iloc[2] == "Crown"


def test_log_assessment_size():
    X = build_features(_raw_frame(ASSESSMENT_HECTARES=[0, 0.2, 59]))
    np.testing.assert_allclose(X["log_assessment_ha"], [0.0, 0.18232, 4.09434], atol=1e-5)


def test_time_features():
    X = build_features(
        _raw_frame(
            REPORTED_DATE=["2015-05-09 14:30"] * 3,
            ASSESSMENT_DATETIME=["2015-05-09 15:00"] * 3,
        )
    )
    assert (X["report_month"] == "05").all()
    assert (X["report_hour"] == 14).all()
    assert (X["hours_report_to_assessment"] == 0.5).all()


def test_make_target_marks_classes_d_and_e():
    y = make_target(pd.DataFrame({"SIZE_CLASS": ["A", "B", "C", "D", "E"]}))
    assert y.tolist() == [0, 0, 0, 1, 1]
    assert y.name == "large_fire"


def test_build_features_does_not_modify_its_input():
    raw = _raw_frame()
    before = raw.copy()
    build_features(raw)
    pd.testing.assert_frame_equal(raw, before)


@pytest.mark.integration
def test_real_data_counts(raw_full):
    X, y = build_features(raw_full), make_target(raw_full)
    assert X.shape == (27828, 18)
    assert y.sum() == 932
    assert (X.isna().sum() > 0).sum() == 10
    assert X["fire_type"].isna().sum() == 2651
    assert X["fuel_type"].isna().mean() == pytest.approx(0.279, abs=0.001)


def test_preprocessor_output_shape(wildfire_sample):
    X, _ = wildfire_sample
    assert build_preprocessor().fit_transform(X).shape == (3000, 78)  # was 80 with the removed cause_group feature


def test_preprocessor_gives_missing_categories_their_own_column(wildfire_sample):
    X, _ = wildfire_sample
    prep = build_preprocessor().fit(X)
    assert any(name.endswith("_missing") for name in prep.get_feature_names_out())


def test_preprocessor_without_missing_category(wildfire_sample):
    X, _ = wildfire_sample
    prep = build_preprocessor(missing_as_category=False)
    transformed = prep.fit_transform(X)
    assert not any(name.endswith("_missing") for name in prep.get_feature_names_out())
    dense = transformed.toarray() if hasattr(transformed, "toarray") else transformed
    assert not np.isnan(dense).any()

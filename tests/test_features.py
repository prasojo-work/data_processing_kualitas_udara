import pandas as pd
import pytest

from airquality.features import (
    CALENDAR_FEATURES,
    TARGET,
    add_calendar,
    add_lags,
    build_supervised,
    feature_columns,
)


def make_series(values, city="a", start="2024-01-01"):
    time = pd.date_range(start, periods=len(values), freq="h")
    return pd.DataFrame({"city": city, "time": time, "pm2_5": list(values)})


def prepared(values, city="a"):
    return add_lags(add_calendar(make_series(values, city=city)))


def lag_columns(frame):
    return [column for column in frame.columns if column.startswith(f"{TARGET}_")]


def test_lag_features_do_not_look_at_future():
    values = [float(value) for value in range(300)]
    cut = 200

    original = prepared(values)
    tampered_values = values[: cut + 1] + [9999.0] * (len(values) - cut - 1)
    tampered = prepared(tampered_values)

    columns = lag_columns(original)
    pd.testing.assert_frame_equal(
        original.loc[:cut, columns], tampered.loc[:cut, columns]
    )


def test_lags_do_not_cross_city_boundary():
    frame = pd.concat(
        [make_series([1.0] * 20, city="a"), make_series([2.0] * 20, city="b")],
        ignore_index=True,
    )

    out = add_lags(frame)
    column = f"{TARGET}_lag_1"

    for city, expected in (("a", 1.0), ("b", 2.0)):
        observed = out[(out["city"] == city) & out[column].notna()][column]
        assert set(observed.unique()) == {expected}


def test_rolling_window_ignores_future_values():
    values = [10.0] * 200
    cut = 150

    original = prepared(values)
    tampered = prepared(values[: cut + 1] + [1e6] * (len(values) - cut - 1))

    columns = [column for column in lag_columns(original) if "roll" in column]
    assert columns

    pd.testing.assert_frame_equal(
        original.loc[:cut, columns], tampered.loc[:cut, columns]
    )


def test_build_supervised_places_target_exactly_hours_ahead():
    frame = prepared(list(range(100)))

    for horizon in (1, 6, 24):
        supervised = build_supervised(frame, horizon=horizon)
        jarak = supervised["target_time"] - supervised["origin_time"]
        assert (jarak.dt.total_seconds() / 3600).eq(horizon).all()

        expected = frame.sort_values(["city", "time"])["pm2_5"].shift(-horizon)
        assert supervised["y"].tolist() == expected.dropna().tolist()


def test_build_supervised_rejects_series_with_missing_hours():
    frame = make_series(range(50)).drop(index=10).reset_index(drop=True)
    frame = add_lags(add_calendar(frame))

    with pytest.raises(ValueError, match="tidak kontinu"):
        build_supervised(frame, horizon=3)


def test_calendar_cyclical_features_stay_within_unit_range():
    frame = add_calendar(make_series(range(240)))

    for column in ("hour_sin", "hour_cos", "dow_sin", "dow_cos", "doy_sin", "doy_cos"):
        assert frame[column].between(-1, 1).all(), column

    assert frame["is_weekend"].isin([0, 1]).all()


def test_feature_columns_excludes_target_and_raw_time_columns():
    frame = prepared(list(range(300)))
    columns = feature_columns(frame)

    assert f"{TARGET}_now" in columns
    assert f"{TARGET}_lag_1" in columns
    assert "time" not in columns
    assert "y" not in columns
    assert set(CALENDAR_FEATURES).issubset(columns)


def test_gap_prone_feature_is_excluded_by_default_but_can_be_restored():
    frame = prepared(list(range(300)))
    frame["boundary_layer_height"] = 100.0

    assert "boundary_layer_height" not in feature_columns(frame)
    assert "boundary_layer_height" in feature_columns(frame, exclude=())

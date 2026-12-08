import numpy as np
import pandas as pd
import pytest

from airquality.backtest import (
    DEFAULT_SPECS,
    error_metrics,
    forward,
    inverse,
    seasonal_naive_prediction,
    walk_forward_folds,
)
from airquality.features import add_calendar, add_lags, build_supervised


def make_series(values, city="a"):
    time = pd.date_range("2024-01-01", periods=len(values), freq="h")
    return pd.DataFrame({"city": city, "time": time, "pm2_5": [float(v) for v in values]})


def supervised(values, horizon):
    return build_supervised(add_lags(add_calendar(make_series(values))), horizon)


def test_seasonal_naive_for_one_hour_uses_value_23_hours_back():
    values = [float(v) for v in range(240)]
    sup = supervised(values, 1)
    prediction = seasonal_naive_prediction(sup, 1)

    series = pd.Series(values, index=pd.date_range("2024-01-01", periods=240, freq="h"))
    for i in range(30, 50):
        origin = sup["origin_time"].iloc[i]
        assert prediction[i] == series[origin - pd.Timedelta(hours=23)]


def test_seasonal_naive_for_24_hours_uses_current_value():
    values = [float(v) for v in range(240)]
    sup = supervised(values, 24)
    prediction = seasonal_naive_prediction(sup, 24)

    assert np.allclose(prediction, sup["pm2_5_now"].to_numpy())


def test_seasonal_naive_does_not_look_ahead():
    values = [float(v) for v in range(300)]
    cut = 200

    original = supervised(values, 6)
    tampered = supervised(values[: cut + 1] + [9999.0] * (len(values) - cut - 1), 6)

    original_prediction = seasonal_naive_prediction(original, 6)
    tampered_prediction = seasonal_naive_prediction(tampered, 6)

    np.testing.assert_array_equal(
        original_prediction[: cut + 1], tampered_prediction[: cut + 1]
    )


def test_fold_windows_are_ordered_and_contiguous():
    origins = pd.Series(pd.date_range("2024-01-01", "2024-12-31 23:00", freq="h"))
    folds = walk_forward_folds(origins, n_folds=3)

    assert len(folds) == 3
    assert folds[0][0] > origins.min()
    for (_, previous_end), (next_start, _) in zip(folds, folds[1:]):
        assert previous_end == next_start
    assert folds[-1][1] > origins.max()


def test_error_metrics_match_manual_computation():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 1.0])

    mae, rmse, mase = error_metrics(y_true, y_pred, scale=1.0)

    assert mae == pytest.approx(2 / 3)
    assert rmse == pytest.approx(np.sqrt(4 / 3))
    assert mase == pytest.approx(2 / 3)


def test_error_metrics_return_nan_mase_when_scale_is_unusable():
    _, _, mase = error_metrics(np.array([1.0]), np.array([1.0]), scale=0.0)
    assert np.isnan(mase)


def test_log_transform_roundtrips_non_negative_values():
    values = np.array([0.0, 1.0, 50.0, 3255.9])
    restored = inverse(forward(values, "log1p"), "log1p")

    np.testing.assert_allclose(restored, values, rtol=1e-9)


def test_identity_transform_leaves_values_unchanged():
    values = np.array([0.0, 2.5, 17.0])

    np.testing.assert_array_equal(forward(values, "none"), values)
    np.testing.assert_array_equal(inverse(values, "none"), values)


def test_default_spec_names_are_unique():
    names = [spec.name for spec in DEFAULT_SPECS]

    assert len(names) == len(set(names))

import numpy as np
import pandas as pd

from airquality.conformal import (
    apply_adjustment,
    conformal_quantile,
    conformity_scores,
    split_fit_calibration,
)


def test_conformity_scores_are_negative_inside_and_positive_outside():
    y_true = np.array([5.0, 0.0, 14.0])
    lower = np.zeros(3)
    upper = np.full(3, 10.0)

    np.testing.assert_array_equal(
        conformity_scores(y_true, lower, upper), [-5.0, 0.0, 4.0]
    )


def test_conformity_scores_measure_how_far_values_fall_outside():
    y_true = np.array([-3.0, 14.0])
    lower = np.zeros(2)
    upper = np.full(2, 10.0)

    np.testing.assert_array_equal(conformity_scores(y_true, lower, upper), [3.0, 4.0])


def test_conformal_quantile_returns_expected_order_statistic():
    scores = np.arange(1, 11, dtype=float)

    # alpha = 0,2 dengan n = 10 memberi peringkat ceil(11 * 0,8) = 9.
    assert conformal_quantile(scores, 0.2) == 9.0


def test_conformal_quantile_is_infinite_when_rank_exceeds_sample_size():
    scores = np.array([1.0, 2.0])

    assert conformal_quantile(scores, 0.1) == float("inf")


def test_apply_adjustment_widens_both_sides():
    lower, upper = apply_adjustment(np.array([1.0, 2.0]), np.array([3.0, 4.0]), 0.5)

    np.testing.assert_array_equal(lower, [0.5, 1.5])
    np.testing.assert_array_equal(upper, [3.5, 4.5])


def test_split_fit_calibration_respects_time_order():
    times = pd.date_range("2024-01-01", periods=100, freq="h")
    frame = pd.DataFrame({"origin_time": np.repeat(times, 2), "value": range(200)})

    fitting, calibration = split_fit_calibration(frame, fraction=0.2)

    assert not calibration.empty
    assert fitting["origin_time"].max() < calibration["origin_time"].min()


def test_split_fit_calibration_handles_single_origin():
    frame = pd.DataFrame({"origin_time": [pd.Timestamp("2024-01-01")], "value": [1]})

    fitting, calibration = split_fit_calibration(frame, fraction=0.2)

    assert calibration.empty
    assert len(fitting) == 1


def test_conformal_interval_achieves_nominal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    n = 4000
    y_true = rng.normal(0, 1, n)

    # Interval lebar tetap yang tidak mengetahui nilai sebenarnya; cakupan
    # mentahnya sekitar 0,68 sehingga kalibrasi memang harus melebarkannya.
    lower = -1.0 + rng.normal(0, 0.3, n)
    upper = 1.0 + rng.normal(0, 0.3, n)

    calibration_slice = slice(0, n // 2)
    test_slice = slice(n // 2, n)

    scores = conformity_scores(
        y_true[calibration_slice], lower[calibration_slice], upper[calibration_slice]
    )
    margin = conformal_quantile(scores, alpha=0.2)
    low_adj, high_adj = apply_adjustment(lower[test_slice], upper[test_slice], margin)

    coverage = np.mean((y_true[test_slice] >= low_adj) & (y_true[test_slice] <= high_adj))
    assert 0.78 <= coverage <= 0.92

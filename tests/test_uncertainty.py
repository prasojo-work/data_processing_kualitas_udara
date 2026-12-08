import numpy as np
import pytest

from airquality.uncertainty import (
    classification_metrics,
    empirical_coverage,
    mean_interval_width,
)


def test_empirical_coverage_counts_only_points_inside_interval():
    y_true = np.array([1.0, 2.0, 3.0, 4.0])
    lower = np.full(4, 0.5)
    upper = np.full(4, 1.5)

    assert empirical_coverage(y_true, lower, upper) == pytest.approx(0.25)


def test_empirical_coverage_is_one_when_interval_covers_everything():
    y_true = np.array([0.0, 10.0, 100.0])
    lower = np.full(3, -1.0)
    upper = np.full(3, 200.0)

    assert empirical_coverage(y_true, lower, upper) == 1.0


def test_empirical_coverage_is_zero_when_interval_misses_everything():
    y_true = np.array([5.0, 5.0])

    assert empirical_coverage(y_true, np.zeros(2), np.ones(2)) == 0.0


def test_mean_interval_width_is_average_of_both_bounds():
    lower = np.array([0.0, 2.0])
    upper = np.array([4.0, 6.0])

    assert mean_interval_width(lower, upper) == pytest.approx(4.0)


def test_classification_metrics_match_manual_computation():
    y_true = np.array([10.0, 50.0, 60.0, 20.0])
    probability = np.array([0.1, 0.9, 0.2, 0.05])

    metrics = classification_metrics(y_true, probability, threshold=35.0)

    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(0.5)
    assert metrics["base_rate"] == pytest.approx(0.5)
    assert metrics["n_positive"] == 2


def test_classification_metrics_are_undefined_without_positives():
    y_true = np.array([1.0, 2.0])
    probability = np.array([0.01, 0.02])

    metrics = classification_metrics(y_true, probability, threshold=35.0)

    assert np.isnan(metrics["pr_auc"])
    assert np.isnan(metrics["precision"])
    assert np.isnan(metrics["recall"])
    assert metrics["base_rate"] == 0.0
    assert metrics["n_positive"] == 0


def test_precision_is_undefined_when_nothing_is_flagged():
    y_true = np.array([50.0, 10.0])
    probability = np.array([0.1, 0.05])

    metrics = classification_metrics(y_true, probability, threshold=35.0)

    assert np.isnan(metrics["precision"])
    assert metrics["recall"] == 0.0

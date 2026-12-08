"""Kalibrasi conformal untuk interval prediksi.

Regresi kuantil pada data ini menghasilkan cakupan sekitar 0,75 padahal
nominalnya 0,80, artinya interval terlalu sempit. Conformalized Quantile
Regression memperbaikinya dengan mengukur besar pelanggaran pada data kalibrasi
yang tidak dipakai saat melatih, lalu melebarkan interval sebesar kuantil dari
pelanggaran tersebut.

Data kalibrasi selalu diambil dari bagian akhir data latih, bukan diacak,
supaya urutan waktu tetap dihormati.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from airquality.backtest import walk_forward_folds
from airquality.config import CITIES
from airquality.features import add_calendar, add_lags, build_supervised, feature_columns
from airquality.panel import load_panel
from airquality.uncertainty import (
    QUANTILES,
    empirical_coverage,
    mean_interval_width,
    persistence_interval,
    quantile_interval,
)

HORIZONS = (1, 24)
ALPHA = 0.2
CALIB_FRACTION = 0.2
N_FOLDS = 3
MIN_CALIB_ROWS = 100


def conformity_scores(y_true, lower, upper) -> np.ndarray:
    """Skor CQR: positif bila nilai di luar interval, negatif bila di dalam.

    Nilai negatif bukan kekeliruan. Justru itu yang membuat kalibrasi dapat
    menyempitkan interval ketika model ternyata sudah terlalu lebar.
    """
    values = np.asarray(y_true, dtype=float)
    below = np.asarray(lower, dtype=float)
    above = np.asarray(upper, dtype=float)
    return np.maximum(below - values, values - above)


def conformal_quantile(scores, alpha: float = ALPHA) -> float:
    """Kuantil ke-`ceil((n+1)(1-alpha))` dari skor, sesuai split conformal.

    Memakai urutan terkecil, bukan interpolasi, karena jaminan cakupannya
    berlaku untuk statistik urutan.
    """
    ordered = np.sort(np.asarray(scores, dtype=float))
    n = ordered.size
    if n == 0:
        return 0.0
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    if rank > n:
        return float("inf")
    return float(ordered[rank - 1])


def apply_adjustment(lower, upper, margin: float) -> tuple[np.ndarray, np.ndarray]:
    below = np.asarray(lower, dtype=float)
    above = np.asarray(upper, dtype=float)
    return below - margin, above + margin


def split_fit_calibration(
    train: pd.DataFrame, fraction: float = CALIB_FRACTION
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bagi data latih menurut waktu: bagian awal untuk melatih, bagian akhir untuk kalibrasi."""
    origins = np.sort(train["origin_time"].unique())
    if origins.size < 2:
        return train, train.iloc[0:0]
    cut = origins[int(np.floor(origins.size * (1 - fraction)))]
    return train[train["origin_time"] < cut], train[train["origin_time"] >= cut]


def per_city_margins(
    calibration: pd.DataFrame, scores: np.ndarray, alpha: float = ALPHA
) -> dict[str, float]:
    frame = pd.DataFrame({"city": calibration["city"].to_numpy(), "score": scores})
    fallback = conformal_quantile(scores, alpha)
    margins = {}
    for city, group in frame.groupby("city"):
        margins[city] = (
            conformal_quantile(group["score"].to_numpy(), alpha)
            if len(group) >= MIN_CALIB_ROWS
            else fallback
        )
    return margins


def run(
    horizons: tuple[int, ...] = HORIZONS,
    n_folds: int = N_FOLDS,
    alpha: float = ALPHA,
) -> pd.DataFrame:
    featured = add_lags(add_calendar(load_panel()))
    columns = feature_columns(featured)
    city_columns = [f"kota_{city}" for city in CITIES]
    records: list[dict] = []

    for horizon in horizons:
        supervised = (
            build_supervised(featured, horizon)
            .dropna(subset=columns)
            .reset_index(drop=True)
        )

        for fold_index, (test_start, test_end) in enumerate(
            walk_forward_folds(supervised["origin_time"], n_folds), start=1
        ):
            train = supervised[supervised["origin_time"] < test_start]
            test = supervised[
                (supervised["origin_time"] >= test_start)
                & (supervised["origin_time"] < test_end)
            ]
            if train.empty or test.empty:
                continue

            fitting, calibration = split_fit_calibration(train)
            if calibration.empty:
                continue

            low_fit, high_fit = quantile_interval(
                fitting, calibration, columns, city_columns, quantiles=QUANTILES
            )
            scores = conformity_scores(calibration["y"].to_numpy(), low_fit, high_fit)

            margin_global = conformal_quantile(scores, alpha)
            margin_city = per_city_margins(calibration, scores, alpha)

            low_test, high_test = quantile_interval(
                fitting, test, columns, city_columns, quantiles=QUANTILES
            )
            low_persistence, high_persistence = persistence_interval(fitting, test)

            margins_per_row = test["city"].map(margin_city).to_numpy(dtype=float)
            low_city = low_test - margins_per_row
            high_city = high_test + margins_per_row
            low_global, high_global = apply_adjustment(low_test, high_test, margin_global)

            for city in sorted(test["city"].unique()):
                mask = (test["city"] == city).to_numpy()
                target = test["y"].to_numpy()[mask]
                records.append(
                    {
                        "horizon": horizon,
                        "fold": fold_index,
                        "city": city,
                        "n": int(mask.sum()),
                        "margin_global": margin_global,
                        "margin_city": margin_city.get(city, margin_global),
                        "coverage_raw": empirical_coverage(
                            target, low_test[mask], high_test[mask]
                        ),
                        "coverage_global": empirical_coverage(
                            target, low_global[mask], high_global[mask]
                        ),
                        "coverage_city": empirical_coverage(
                            target, low_city[mask], high_city[mask]
                        ),
                        "coverage_persistence": empirical_coverage(
                            target, low_persistence[mask], high_persistence[mask]
                        ),
                        "width_raw": mean_interval_width(low_test[mask], high_test[mask]),
                        "width_global": mean_interval_width(
                            low_global[mask], high_global[mask]
                        ),
                        "width_city": mean_interval_width(low_city[mask], high_city[mask]),
                        "width_persistence": mean_interval_width(
                            low_persistence[mask], high_persistence[mask]
                        ),
                    }
                )
        print(f"horizon {horizon} jam selesai", flush=True)

    return pd.DataFrame(records)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "coverage_raw",
        "coverage_global",
        "coverage_city",
        "coverage_persistence",
        "width_raw",
        "width_global",
        "width_city",
        "width_persistence",
    ]
    return results.groupby("horizon")[columns].mean().round(3)


def main() -> None:
    results = run()
    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "conformal_results.csv", index=False)

    print()
    print(f"=== ringkasan (nominal {1 - ALPHA:.0%}) ===")
    print(summarise(results).to_string())

    print("\n=== per kota, horizon 1 jam ===")
    per_city = (
        results[results["horizon"] == 1]
        .groupby("city")[
            [
                "coverage_raw",
                "coverage_global",
                "coverage_city",
                "coverage_persistence",
                "width_raw",
                "width_city",
            ]
        ]
        .mean()
        .round(3)
    )
    print(per_city.to_string())
    print(f"\nhasil mentah: {output / 'conformal_results.csv'}")


if __name__ == "__main__":
    main()

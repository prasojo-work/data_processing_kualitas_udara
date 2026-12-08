"""Interval prediksi dan klasifikasi jam berbahaya.

Interval dibentuk dengan regresi kuantil pada target selisih, sehingga kedua
batasnya sama-sama mewarisi nilai terakhir. Klasifikasi dibuat terpisah karena
pertanyaannya berbeda: bukan berapa nilainya, melainkan apakah ambang berbahaya
terlampaui. Ambang bawaan 35 ug/m3 mengikuti batas "tidak sehat bagi kelompok
sensitif" pada indeks kualitas udara Amerika (AQI 100).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import average_precision_score, brier_score_loss

from airquality.backtest import (
    HGB_PARAMS,
    ModelSpec,
    add_back,
    design_matrix,
    training_target,
    walk_forward_folds,
)
from airquality.config import CITIES
from airquality.features import (
    TARGET,
    add_calendar,
    add_lags,
    build_supervised,
    feature_columns,
)
from airquality.panel import load_panel

HORIZONS = (1, 24)
QUANTILES = (0.1, 0.9)
THRESHOLD = 35.0
DECISION_CUT = 0.5
N_FOLDS = 3

DELTA_SPEC = ModelSpec(
    name="quantile", kind="hgb", scope="global", target_mode="delta"
)


def empirical_coverage(y_true, lower, upper) -> float:
    """Porsi nilai sebenarnya yang jatuh di dalam interval."""
    values = np.asarray(y_true, dtype=float)
    below = np.asarray(lower, dtype=float)
    above = np.asarray(upper, dtype=float)
    return float(np.mean((values >= below) & (values <= above)))


def mean_interval_width(lower, upper) -> float:
    return float(np.mean(np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)))


def classification_metrics(
    y_true, probability, threshold: float = THRESHOLD
) -> dict[str, float]:
    """Metrik klasifikasi pada ambang bahaya.

    PR-AUC dipakai sebagai ukuran utama, bukan akurasi, karena jam berbahaya
    sangat jarang sehingga model yang selalu menebak "aman" pun akan tampak
    akurat.
    """
    label = (np.asarray(y_true, dtype=float) > threshold).astype(int)
    score = np.asarray(probability, dtype=float)
    predicted = (score >= DECISION_CUT).astype(int)

    positive = int(label.sum())
    predicted_positive = int(predicted.sum())
    true_positive = int(np.sum((predicted == 1) & (label == 1)))

    # Presisi dan recall tidak terdefinisi saat penyebutnya nol. Mengembalikan
    # 0,0 di keadaan itu akan mencemari rata-rata seolah model gagal, padahal
    # yang terjadi adalah tidak ada kejadian untuk diprediksi.
    precision = (
        true_positive / predicted_positive if predicted_positive else float("nan")
    )
    recall = true_positive / positive if positive else float("nan")
    pr_auc = (
        float(average_precision_score(label, score))
        if 0 < positive < len(label)
        else float("nan")
    )

    return {
        "precision": float(precision),
        "recall": float(recall),
        "pr_auc": pr_auc,
        "brier": float(brier_score_loss(label, score)),
        "base_rate": float(label.mean()),
        "n_positive": positive,
    }


def persistence_interval(
    train: pd.DataFrame, test: pd.DataFrame, quantiles: tuple[float, float] = QUANTILES
) -> tuple[np.ndarray, np.ndarray]:
    """Interval naif: nilai terakhir ditambah kuantil selisih dari data latih."""
    delta = train["y"] - train[f"{TARGET}_now"]
    low, high = delta.quantile(list(quantiles))
    base = test[f"{TARGET}_now"].to_numpy(dtype=float)
    return base + float(low), base + float(high)


def quantile_interval(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    city_columns: list[str],
    spec: ModelSpec = DELTA_SPEC,
    quantiles: tuple[float, float] = QUANTILES,
) -> tuple[np.ndarray, np.ndarray]:
    """Interval dari regresi kuantil pada target selisih."""
    train_design = design_matrix(train, columns, city_columns)
    test_design = design_matrix(test, columns, city_columns)
    target = training_target(train, spec)

    bounds = []
    for quantile in quantiles:
        model = HistGradientBoostingRegressor(
            **HGB_PARAMS, loss="quantile", quantile=quantile
        )
        model.fit(train_design, target)
        bounds.append(add_back(model.predict(test_design), test, spec))
    return bounds[0], bounds[1]


def danger_probability(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    city_columns: list[str],
    threshold: float = THRESHOLD,
) -> np.ndarray:
    """Peluang target melampaui ambang bahaya."""
    model = HistGradientBoostingClassifier(**HGB_PARAMS)
    model.fit(
        design_matrix(train, columns, city_columns),
        (train["y"] > threshold).astype(int),
    )
    return model.predict_proba(design_matrix(test, columns, city_columns))[:, 1]


def run(horizons: tuple[int, ...] = HORIZONS, n_folds: int = N_FOLDS) -> pd.DataFrame:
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

            low_model, high_model = quantile_interval(train, test, columns, city_columns)
            low_base, high_base = persistence_interval(train, test)
            probability = danger_probability(train, test, columns, city_columns)

            for city in sorted(test["city"].unique()):
                mask = (test["city"] == city).to_numpy()
                target = test["y"].to_numpy()[mask]
                metrics = classification_metrics(target, probability[mask])
                records.append(
                    {
                        "horizon": horizon,
                        "fold": fold_index,
                        "city": city,
                        "n": int(mask.sum()),
                        "coverage_model": empirical_coverage(
                            target, low_model[mask], high_model[mask]
                        ),
                        "coverage_persistence": empirical_coverage(
                            target, low_base[mask], high_base[mask]
                        ),
                        "width_model": mean_interval_width(low_model[mask], high_model[mask]),
                        "width_persistence": mean_interval_width(
                            low_base[mask], high_base[mask]
                        ),
                        **{f"clf_{name}": value for name, value in metrics.items()},
                    }
                )
        print(f"horizon {horizon} jam selesai", flush=True)

    return pd.DataFrame(records)


def summarise(results: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "coverage_model",
        "coverage_persistence",
        "width_model",
        "width_persistence",
        "clf_pr_auc",
        "clf_precision",
        "clf_recall",
        "clf_brier",
        "clf_base_rate",
    ]
    return results.groupby("horizon")[columns].mean().round(3)


def main() -> None:
    results = run()
    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "uncertainty_results.csv", index=False)

    print()
    print("=== ringkasan (nominal 80% coverage, ambang 35 ug/m3) ===")
    print(summarise(results).to_string())

    print("\n=== per kota, horizon 1 jam ===")
    per_city = (
        results[results["horizon"] == 1]
        .groupby("city")[
            ["coverage_model", "width_model", "clf_pr_auc", "clf_recall", "clf_base_rate"]
        ]
        .mean()
        .round(3)
    )
    print(per_city.to_string())
    print(f"\nhasil mentah: {output / 'uncertainty_results.csv'}")


if __name__ == "__main__":
    main()

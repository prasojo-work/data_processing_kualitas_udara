"""Backtest walk-forward: baseline naif versus beberapa varian model.

Prinsip yang dipegang: setiap fold hanya melatih model pada data yang berakhir
sebelum awal periode uji. Tidak ada pengacakan, tidak ada pencampuran waktu.

Varian model dinyatakan sebagai `ModelSpec`, sehingga perbandingan transformasi
target dan fungsi loss tidak perlu menduplikasi kode pelatihan.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from airquality.config import CITIES
from airquality.features import (
    TARGET,
    add_calendar,
    add_lags,
    build_supervised,
    feature_columns,
)
from airquality.panel import load_panel

HORIZONS = (1, 24, 72)
N_FOLDS = 3
INITIAL_FRACTION = 0.6
SEASON_LENGTH = 24

HGB_PARAMS = {
    "max_iter": 150,
    "learning_rate": 0.08,
    "max_leaf_nodes": 31,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "random_state": 0,
}


@dataclass(frozen=True)
class ModelSpec:
    """Satu varian model yang diadu pada backtest.

    `target_mode` menentukan apakah model belajar level target (`level`) atau
    selisihnya terhadap nilai jam berjalan (`delta`). Mode delta membuat
    persistence menjadi dasar prediksi, sehingga lonjakan tetap terbawa.
    """

    name: str
    kind: str
    scope: str = "none"
    transform: str = "none"
    loss: str = "squared_error"
    target_mode: str = "level"


DEFAULT_SPECS = (
    ModelSpec(name="persistence", kind="persistence"),
    ModelSpec(name="seasonal_naive", kind="seasonal"),
    ModelSpec(name="hgb_local", kind="hgb", scope="local"),
    ModelSpec(name="hgb_global", kind="hgb", scope="global"),
    ModelSpec(name="hgb_local_log", kind="hgb", scope="local", transform="log1p"),
    ModelSpec(name="hgb_global_log", kind="hgb", scope="global", transform="log1p"),
    ModelSpec(name="hgb_local_delta", kind="hgb", scope="local", target_mode="delta"),
    ModelSpec(name="hgb_global_delta", kind="hgb", scope="global", target_mode="delta"),
)


def forward(values, transform: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if transform == "log1p":
        return np.log1p(np.clip(array, 0, None))
    return array


def inverse(values, transform: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if transform == "log1p":
        return np.expm1(array)
    return array


def training_target(frame: pd.DataFrame, spec: ModelSpec) -> np.ndarray:
    """Nilai yang dilatih model: level target, atau selisihnya terhadap jam berjalan."""
    values = frame["y"]
    if spec.target_mode == "delta":
        values = values - frame[f"{TARGET}_now"]
    return forward(values, spec.transform)


def add_back(values: np.ndarray, test: pd.DataFrame, spec: ModelSpec) -> np.ndarray:
    """Kembalikan prediksi mentah model ke skala level target."""
    restored = inverse(values, spec.transform)
    if spec.target_mode == "delta":
        restored = restored + test[f"{TARGET}_now"].to_numpy(dtype=float)
    return restored


def seasonal_naive_prediction(
    frame: pd.DataFrame, horizon: int, period: int = SEASON_LENGTH
) -> np.ndarray:
    """Naif musiman: nilai terakhir pada jam yang sama, diambil sebelum waktu asal.

    Untuk target `t + horizon`, jarak mundurnya `(period - horizon % period) % period`
    sehingga selalu jatuh pada atau sebelum `t`. Horizon kelipatan 24 karena itu
    identik dengan persistence, dan itu konsekuensi definisi, bukan kekeliruan.
    """
    lag = (period - horizon % period) % period
    if lag == 0:
        return frame[f"{TARGET}_now"].to_numpy(dtype=float)

    lookup = frame[["city", "time", TARGET]].rename(
        columns={"time": "lookup_time", TARGET: "prediction"}
    )
    keys = pd.DataFrame(
        {
            "city": frame["city"].to_numpy(),
            "lookup_time": (frame["origin_time"] - pd.Timedelta(hours=lag)).to_numpy(),
        }
    )
    merged = keys.merge(lookup, on=["city", "lookup_time"], how="left")
    return merged["prediction"].to_numpy(dtype=float)


def walk_forward_folds(
    origins: pd.Series, n_folds: int = N_FOLDS, initial_fraction: float = INITIAL_FRACTION
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Bagi periode setelah latihan awal menjadi beberapa jendela uji berurutan."""
    start = origins.min()
    end = origins.max() + pd.Timedelta(hours=1)
    first_test = start + (end - start) * initial_fraction
    edges = pd.date_range(first_test, end, periods=n_folds + 1)
    return [(edges[i], edges[i + 1]) for i in range(n_folds)]


def error_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, scale: float
) -> tuple[float, float, float]:
    residual = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual**2)))
    mase = float(mae / scale) if scale and np.isfinite(scale) and scale > 0 else np.nan
    return mae, rmse, mase


def design_matrix(frame: pd.DataFrame, columns: list[str], city_columns: list[str]) -> pd.DataFrame:
    dummies = pd.get_dummies(frame["city"], prefix="kota")
    dummies = dummies.reindex(columns=city_columns, fill_value=0).astype("float32")
    base = frame[columns].reset_index(drop=True).astype("float32")
    return pd.concat([base, dummies.reset_index(drop=True)], axis=1)


def _fit_one(
    train: pd.DataFrame, features: pd.DataFrame, spec: ModelSpec
) -> HistGradientBoostingRegressor:
    model = HistGradientBoostingRegressor(**HGB_PARAMS, loss=spec.loss)
    model.fit(features, training_target(train, spec))
    return model


def fit_predict_global(
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    city_columns: list[str],
    spec: ModelSpec,
) -> np.ndarray:
    model = _fit_one(train, design_matrix(train, columns, city_columns), spec)
    raw = model.predict(design_matrix(test, columns, city_columns))
    return add_back(raw, test, spec)


def fit_predict_local(
    train: pd.DataFrame, test: pd.DataFrame, columns: list[str], spec: ModelSpec
) -> np.ndarray:
    output = np.full(len(test), np.nan)
    for city, train_group in train.groupby("city"):
        mask = (test["city"] == city).to_numpy()
        if not mask.any():
            continue
        model = _fit_one(train_group, train_group[columns], spec)
        output[mask] = model.predict(test.loc[mask, columns])
    return add_back(output, test, spec)


def _predict(
    spec: ModelSpec,
    train: pd.DataFrame,
    test: pd.DataFrame,
    columns: list[str],
    city_columns: list[str],
) -> np.ndarray:
    if spec.kind == "persistence":
        return test[f"{TARGET}_now"].to_numpy(dtype=float)
    if spec.kind == "seasonal":
        return test["seasonal"].to_numpy(dtype=float)
    if spec.scope == "global":
        return fit_predict_global(train, test, columns, city_columns, spec)
    return fit_predict_local(train, test, columns, spec)


def run(
    horizons: tuple[int, ...] = HORIZONS,
    n_folds: int = N_FOLDS,
    specs: tuple[ModelSpec, ...] = DEFAULT_SPECS,
) -> pd.DataFrame:
    featured = add_lags(add_calendar(load_panel()))
    columns = feature_columns(featured)
    city_columns = [f"kota_{city}" for city in CITIES]
    records: list[dict] = []

    for horizon in horizons:
        supervised = build_supervised(featured, horizon)
        supervised = supervised.dropna(subset=columns).reset_index(drop=True)
        supervised["seasonal"] = seasonal_naive_prediction(supervised, horizon)
        supervised = supervised.dropna(subset=["seasonal"]).reset_index(drop=True)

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

            scales = (
                train.assign(galat=(train["y"] - train["seasonal"]).abs())
                .groupby("city")["galat"]
                .mean()
            )

            for spec in specs:
                raw = _predict(spec, train, test, columns, city_columns)
                scored = test[["city", "y"]].assign(
                    prediction=np.clip(np.asarray(raw, dtype=float), 0, None)
                )
                for city, group in scored.groupby("city"):
                    mae, rmse, mase = error_metrics(
                        group["y"].to_numpy(),
                        group["prediction"].to_numpy(),
                        float(scales.get(city, np.nan)),
                    )
                    records.append(
                        {
                            "horizon": horizon,
                            "fold": fold_index,
                            "test_start": test_start,
                            "model": spec.name,
                            "city": city,
                            "n": len(group),
                            "mae": mae,
                            "rmse": rmse,
                            "mase": mase,
                        }
                    )
        print(f"horizon {horizon} jam selesai", flush=True)

    return pd.DataFrame(records)


def compare(results: pd.DataFrame, horizon: int | None = None) -> pd.DataFrame:
    """Rata-rata metrik per horizon dan model, diurutkan dari MASE terbaik."""
    subset = results if horizon is None else results[results["horizon"] == horizon]
    summary = (
        subset.groupby(["horizon", "model"])[["mae", "rmse", "mase"]]
        .mean()
        .round(3)
        .reset_index()
    )
    return summary.sort_values(["horizon", "mase"]).reset_index(drop=True)


def main() -> None:
    results = run()
    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)
    results.to_csv(output / "backtest_results.csv", index=False)

    print()
    print(compare(results).to_string(index=False))
    print(f"\nhasil mentah: {output / 'backtest_results.csv'}")


if __name__ == "__main__":
    main()

"""Backtest walk-forward: baseline naif versus model global dan per kota.

Prinsip yang dipegang: setiap fold hanya melatih model pada data yang berakhir
sebelum awal periode uji. Tidak ada pengacakan, tidak ada pencampuran waktu.
"""

from __future__ import annotations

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

MODELS = ("persistence", "seasonal_naive", "hgb_global", "hgb_local")


def seasonal_naive_prediction(
    frame: pd.DataFrame, horizon: int, period: int = SEASON_LENGTH
) -> np.ndarray:
    """Naif musiman: nilai terakhir pada jam yang sama, diambil sebelum waktu asal.

    Untuk target `t + horizon`, jarak mundurnya `(period - horizon % period) % period`
    sehingga selalu jatuh pada atau sebelum `t`. Horizon 24 dan 72 jam memakai
    nilai pada `t` itu sendiri, yang sudah teramati.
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


def _design(frame: pd.DataFrame, columns: list[str], city_columns: list[str]) -> pd.DataFrame:
    dummies = pd.get_dummies(frame["city"], prefix="kota")
    dummies = dummies.reindex(columns=city_columns, fill_value=0).astype("float32")
    base = frame[columns].reset_index(drop=True).astype("float32")
    return pd.concat([base, dummies.reset_index(drop=True)], axis=1)


def fit_predict_global(
    train: pd.DataFrame, test: pd.DataFrame, columns: list[str], city_columns: list[str]
) -> np.ndarray:
    model = HistGradientBoostingRegressor(**HGB_PARAMS)
    model.fit(_design(train, columns, city_columns), train["y"])
    return model.predict(_design(test, columns, city_columns))


def fit_predict_local(
    train: pd.DataFrame, test: pd.DataFrame, columns: list[str]
) -> np.ndarray:
    output = np.full(len(test), np.nan)
    for city, train_group in train.groupby("city"):
        mask = (test["city"] == city).to_numpy()
        if not mask.any():
            continue
        model = HistGradientBoostingRegressor(**HGB_PARAMS)
        model.fit(train_group[columns], train_group["y"])
        output[mask] = model.predict(test.loc[mask, columns])
    return output


def run(
    horizons: tuple[int, ...] = HORIZONS, n_folds: int = N_FOLDS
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

        folds = walk_forward_folds(supervised["origin_time"], n_folds)
        for fold_index, (test_start, test_end) in enumerate(folds, start=1):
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

            predictions = {
                "persistence": test[f"{TARGET}_now"].to_numpy(dtype=float),
                "seasonal_naive": test["seasonal"].to_numpy(dtype=float),
                "hgb_global": fit_predict_global(train, test, columns, city_columns),
                "hgb_local": fit_predict_local(train, test, columns),
            }

            for model_name, raw in predictions.items():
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
                            "model": model_name,
                            "city": city,
                            "n": len(group),
                            "mae": mae,
                            "rmse": rmse,
                            "mase": mase,
                        }
                    )
        print(f"horizon {horizon} jam selesai", flush=True)

    return pd.DataFrame(records)


def compare(results: pd.DataFrame) -> pd.DataFrame:
    """Rata-rata metrik per horizon dan model, diurutkan dari MASE terbaik."""
    summary = (
        results.groupby(["horizon", "model"])[["mae", "rmse", "mase"]]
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

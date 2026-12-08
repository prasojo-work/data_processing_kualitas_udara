"""Pembentukan fitur lag, kalender, dan rolling window tanpa kebocoran data.

Aturan yang dipegang modul ini: untuk satu baris dengan waktu asal `t`, seluruh
fitur hanya boleh memakai informasi sampai `t` inklusif. Target berada di
`t + horizon`. Karena itu semua lag dan rolling dihitung per kota pada data
yang terurut waktu, tidak pernah menyentuh nilai setelah `t`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TARGET = "pm2_5"

LAGS = (1, 2, 3, 6, 12, 24, 48, 168)
ROLL_WINDOWS = (6, 24, 168)

WEATHER_FEATURES = (
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
    "surface_pressure",
)

# Arsip ERA5 tidak memuat boundary_layer_height pada 2024-01-01 sampai
# 2024-07-01, dan celah itu identik di semua kota sehingga membuang 12,4% baris.
# Kolom ini dikeluarkan secara bawaan; memasukkannya kembali harus melalui
# imputasi yang dampaknya diukur, bukan diasumsikan.
GAP_PRONE_FEATURES = ("boundary_layer_height",)

CALENDAR_FEATURES = (
    "hour",
    "dayofweek",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
)


def _sorted_by_time(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.sort_values(["city", "time"]).reset_index(drop=True)


def add_calendar(frame: pd.DataFrame) -> pd.DataFrame:
    """Kolom kalender linear dan siklikal.

    Versi siklikal diperlukan karena jam 23 dan jam 0 sebenarnya berdekatan,
    sesuatu yang tidak bisa ditangkap model pohon bila hanya ada kolom integer.
    """
    out = frame.copy()
    time = out["time"]
    out["hour"] = time.dt.hour
    out["dayofweek"] = time.dt.day_of_week
    out["month"] = time.dt.month
    out["is_weekend"] = out["dayofweek"].ge(5).astype("int8")

    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)

    day_of_year = time.dt.day_of_year
    out["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    out["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    return out


def add_lags(
    frame: pd.DataFrame,
    target: str = TARGET,
    lags: tuple[int, ...] = LAGS,
    windows: tuple[int, ...] = ROLL_WINDOWS,
) -> pd.DataFrame:
    """Lag dan rolling statistik per kota.

    Rolling dihitung sampai `t` inklusif, karena pada waktu asal `t` nilai
    `target[t]` sudah teramati. Yang dilarang adalah memakai `t + 1` ke atas.
    """
    out = _sorted_by_time(frame)
    grouped = out.groupby("city", group_keys=False)[target]

    out[f"{target}_now"] = out[target]
    for lag in lags:
        out[f"{target}_lag_{lag}"] = grouped.shift(lag)

    for window in windows:
        rolling = grouped.transform(lambda series: series.rolling(window).mean())
        out[f"{target}_roll_mean_{window}"] = rolling
        spread = grouped.transform(lambda series: series.rolling(window).std())
        out[f"{target}_roll_std_{window}"] = spread

    return out


def build_supervised(
    frame: pd.DataFrame, horizon: int, target: str = TARGET
) -> pd.DataFrame:
    """Susun dataset terawasi untuk satu horizon.

    Setiap baris adalah satu titik asal `t`; kolom `y` berisi nilai target pada
    `t + horizon`. Baris tanpa target (ujung tiap kota) dibuang.
    """
    out = _sorted_by_time(frame)
    out["origin_time"] = out["time"]
    out["target_time"] = out.groupby("city", group_keys=False)["time"].shift(-horizon)
    out["y"] = out.groupby("city", group_keys=False)[target].shift(-horizon)
    out["horizon"] = horizon

    jarak = (out["target_time"] - out["origin_time"]).dt.total_seconds() / 3600
    if not jarak.dropna().eq(horizon).all():
        raise ValueError(
            "data tidak kontinu per jam, sehingga t + horizon tidak sama dengan "
            f"jarak {horizon} jam. Periksa kelengkapan seri sebelum membentuk fitur."
        )

    return out.dropna(subset=["y"]).reset_index(drop=True)


def feature_columns(
    frame: pd.DataFrame,
    target: str = TARGET,
    exclude: tuple[str, ...] = GAP_PRONE_FEATURES,
) -> list[str]:
    """Daftar kolom yang boleh masuk model, tanpa kolom target dan waktu."""
    prefixes = (f"{target}_now", f"{target}_lag_", f"{target}_roll_")
    selected = [
        column
        for column in frame.columns
        if column.startswith(prefixes) or column in CALENDAR_FEATURES or column in WEATHER_FEATURES
    ]
    return sorted(column for column in selected if column not in exclude)

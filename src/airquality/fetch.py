"""Unduh data kualitas udara dan cuaca dari Open-Meteo."""

from __future__ import annotations

import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests

from airquality.config import (
    AIR_VARS,
    CITIES,
    END_DATE,
    START_DATE,
    TIMEZONE,
    WEATHER_VARS,
)

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
RAW_DIR = Path("data/raw")


def year_windows(start: date, end: date) -> list[tuple[date, date]]:
    """Pecah rentang menjadi potongan per tahun agar tiap respons tetap kecil."""
    windows: list[tuple[date, date]] = []
    cursor = start
    while cursor <= end:
        windows.append((cursor, min(date(cursor.year, 12, 31), end)))
        cursor = date(cursor.year + 1, 1, 1)
    return windows


def request_json(
    url: str, params: dict, session: requests.Session, retries: int = 5
) -> dict:
    """GET dengan retry untuk kegagalan jaringan maupun kode status sementara."""
    for attempt in range(retries):
        try:
            response = session.get(url, params=params, timeout=(15, 90))
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(4 * (attempt + 1))
            continue
        if response.status_code == 200:
            return response.json()
        if response.status_code in (429, 500, 502, 503, 504):
            time.sleep(4 * (attempt + 1))
            continue
        response.raise_for_status()
    raise RuntimeError(f"gagal mengambil {url} setelah {retries} percobaan")


def to_frame(payload: dict, variables: list[str]) -> pd.DataFrame:
    """Ubah payload Open-Meteo menjadi DataFrame dengan kolom yang diurus sendiri."""
    frame = pd.DataFrame(payload["hourly"])
    frame["time"] = pd.to_datetime(frame["time"])
    missing = [name for name in variables if name not in frame.columns]
    if missing:
        raise KeyError(f"variabel tidak dikembalikan API: {missing}")
    return frame[["time", *variables]]


def fetch_city(
    name: str,
    latitude: float,
    longitude: float,
    start: date,
    end: date,
    session: requests.Session,
) -> pd.DataFrame:
    air_parts: list[pd.DataFrame] = []
    weather_parts: list[pd.DataFrame] = []

    for window_start, window_end in year_windows(start, end):
        common = {
            "latitude": latitude,
            "longitude": longitude,
            "start_date": window_start.isoformat(),
            "end_date": window_end.isoformat(),
            "timezone": TIMEZONE,
        }
        air_parts.append(
            to_frame(
                request_json(AIR_URL, {**common, "hourly": ",".join(AIR_VARS)}, session),
                AIR_VARS,
            )
        )
        time.sleep(1.0)
        weather_parts.append(
            to_frame(
                request_json(
                    WEATHER_URL, {**common, "hourly": ",".join(WEATHER_VARS)}, session
                ),
                WEATHER_VARS,
            )
        )
        time.sleep(1.0)
        print(f"  {window_start.year}: {len(air_parts[-1])} jam", flush=True)

    air = pd.concat(air_parts, ignore_index=True)
    weather = pd.concat(weather_parts, ignore_index=True)
    merged = air.merge(weather, on="time", how="outer").sort_values("time")
    merged = merged.reset_index(drop=True)
    merged.insert(0, "city", name)
    return merged


def main(force: bool = False) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    frames: list[pd.DataFrame] = []

    with requests.Session() as session:
        for name, (latitude, longitude) in CITIES.items():
            path = RAW_DIR / f"{name}.parquet"
            if path.exists() and not force:
                print(f"[{name}] dilewati, sudah ada di {path}", flush=True)
                frames.append(pd.read_parquet(path))
                continue
            print(f"[{name}]", flush=True)
            frame = fetch_city(name, latitude, longitude, START_DATE, END_DATE, session)
            frame.to_parquet(path, index=False)
            frames.append(frame)

    panel = pd.concat(frames, ignore_index=True)
    panel.to_parquet(RAW_DIR / "panel.parquet", index=False)

    print(f"\ntotal   : {len(panel):,} baris")
    print(f"kota    : {panel['city'].nunique()}")
    print(f"rentang : {panel['time'].min()} -> {panel['time'].max()}")


if __name__ == "__main__":
    main(force="--force" in sys.argv)

"""Ringkasan kualitas data panel: kelengkapan, duplikat, dan kesinambungan jam."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PANEL_PATH = Path("data/raw/panel.parquet")


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    by_city = frame.groupby("city")
    summary = pd.DataFrame(
        {
            "jam": by_city["time"].size(),
            "awal": by_city["time"].min(),
            "akhir": by_city["time"].max(),
            "kosong": frame.drop(columns=["city"]).isna().groupby(frame["city"]).sum().sum(axis=1),
            "pm2_5_median": by_city["pm2_5"].median().round(1),
            "pm2_5_max": by_city["pm2_5"].max().round(1),
        }
    )

    expected = (summary["akhir"] - summary["awal"]).dt.total_seconds() / 3600 + 1
    summary["jam_terlewat"] = (expected - summary["jam"]).astype(int)
    return summary


def main() -> None:
    if not PANEL_PATH.exists():
        raise SystemExit(
            "panel.parquet belum ada. Jalankan dulu: uv run python -m airquality.fetch"
        )

    frame = pd.read_parquet(PANEL_PATH)
    print(f"bentuk  : {frame.shape[0]:,} baris x {frame.shape[1]} kolom")
    print(f"rentang : {frame['time'].min()} -> {frame['time'].max()}")
    print(f"kota    : {frame['city'].nunique()}")
    print(f"kolom   : {', '.join(frame.columns)}\n")

    duplicates = frame.duplicated(subset=["city", "time"]).sum()
    print(f"duplikat (city, time) : {duplicates}")
    print(f"baris pm2_5 kosong    : {frame['pm2_5'].isna().sum()}\n")

    print(summarize(frame).to_string())


if __name__ == "__main__":
    main()

"""Pemuatan panel dan penambahan kolom kalender."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

RELATIVE_PANEL_PATH = Path("data") / "raw" / "panel.parquet"


def default_panel_path() -> Path:
    """Cari panel.parquet dari direktori kerja lalu ke atas.

    Notebook dijalankan dari notebooks/, sedangkan skrip dari root repo. Dengan
    pencarian ke atas, keduanya menemukan berkas yang sama tanpa perlu path
    relatif yang berbeda-beda di tiap pemanggil.
    """
    for base in (Path.cwd(), *Path.cwd().parents):
        candidate = base / RELATIVE_PANEL_PATH
        if candidate.exists():
            return candidate
    return RELATIVE_PANEL_PATH


def load_panel(path: Path | None = None) -> pd.DataFrame:
    """Baca panel hasil unduhan lalu tambahkan kolom kalender.

    Kolom kalender dipakai bersama oleh notebook EDA dan (nanti) pembentukan
    fitur, supaya definisinya hanya ada di satu tempat.
    """
    resolved = Path(path) if path is not None else default_panel_path()
    if not resolved.exists():
        raise FileNotFoundError(
            f"{resolved} tidak ada. Jalankan dulu: uv run python -m airquality.fetch"
        )

    frame = pd.read_parquet(resolved)
    frame["year"] = frame["time"].dt.year
    frame["month"] = frame["time"].dt.month
    frame["dayofweek"] = frame["time"].dt.day_of_week
    frame["hour"] = frame["time"].dt.hour
    return frame

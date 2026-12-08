"""Konfigurasi dataset: kota, rentang waktu, dan variabel yang diunduh."""

from __future__ import annotations

from datetime import date

# Koordinat pusat kota. Satu titik per kota, bukan rata-rata stasiun.
CITIES: dict[str, tuple[float, float]] = {
    "jakarta": (-6.2088, 106.8456),
    "bandung": (-6.9175, 107.6191),
    "surabaya": (-7.2575, 112.7521),
    "medan": (3.5952, 98.6722),
    "semarang": (-6.9932, 110.4203),
    "makassar": (-5.1477, 119.4327),
    "palangka_raya": (-2.2080, 113.9167),
}

# Arsip CAMS baru terisi mulai sekitar September 2022; tanggal ini dipilih
# setelah pengujian langsung agar tidak ada bulan kosong di awal seri.
START_DATE = date(2022, 10, 1)

# Sengaja dipatok, bukan date.today(), supaya hasil unduhan bisa direproduksi.
END_DATE = date(2026, 12, 1)

AIR_VARS = [
    "pm2_5",
    "pm10",
    "nitrogen_dioxide",
    "carbon_monoxide",
    "ozone",
    "sulphur_dioxide",
    "us_aqi",
]

WEATHER_VARS = [
    "temperature_2m",
    "relative_humidity_2m",
    "precipitation",
    "wind_speed_10m",
    "wind_direction_10m",
    "boundary_layer_height",
    "surface_pressure",
]

TIMEZONE = "Asia/Jakarta"

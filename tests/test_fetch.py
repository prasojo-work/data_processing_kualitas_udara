from datetime import date

import pandas as pd

from airquality.config import CITIES
from airquality.fetch import to_frame, year_windows


def test_year_windows_cover_range_without_gap_or_overlap():
    windows = year_windows(date(2022, 10, 1), date(2024, 3, 15))

    assert windows[0][0] == date(2022, 10, 1)
    assert windows[-1][1] == date(2024, 3, 15)
    for (_, previous_end), (next_start, _) in zip(windows, windows[1:]):
        assert (next_start - previous_end).days == 1


def test_to_frame_keeps_only_requested_variables():
    payload = {
        "hourly": {
            "time": ["2025-01-01T00:00", "2025-01-01T01:00"],
            "pm2_5": [10.0, 11.0],
            "unrequested": [1, 2],
        }
    }

    frame = to_frame(payload, ["pm2_5"])

    assert list(frame.columns) == ["time", "pm2_5"]
    assert frame["time"].iloc[0] == pd.Timestamp("2025-01-01 00:00")


def test_to_frame_rejects_missing_variable():
    payload = {"hourly": {"time": ["2025-01-01T00:00"], "pm2_5": [10.0]}}

    try:
        to_frame(payload, ["pm10"])
    except KeyError as error:
        assert "pm10" in str(error)
    else:
        raise AssertionError("variabel yang tidak ada seharusnya memicu KeyError")


def test_city_coordinates_are_within_valid_bounds():
    for name, (latitude, longitude) in CITIES.items():
        assert -90 <= latitude <= 90, name
        assert -180 <= longitude <= 180, name

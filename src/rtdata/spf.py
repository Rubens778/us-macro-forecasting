"""Survey of Professional Forecasters: median forecast of industrial production.

A side comparison, not a predictor and not a direct rival. The survey forecasts
QUARTERLY averages four times a year, while the project forecasts growth between two
months. Exact publication dates are known from the third quarter of 1990.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import LAST_DEV, month
from .raw import _open_workbook
from .sources import raw_path
from .vintages import TestPeriodLocked


def release_dates() -> pd.Series:
    year, out = None, {}
    for line in raw_path("spf_dates").read_text(encoding="latin-1").splitlines():
        m = re.match(r"\s*(\d{4})?\s*Q([1-4])\s+\S+\s+(\d+/\d+/\d+)", line)
        if m:
            year = int(m[1]) if m[1] else year
            out[pd.Period(year=year, quarter=int(m[2]), freq="Q")] = pd.to_datetime(m[3], format="%m/%d/%y")
    return pd.Series(out, name="released")


def spf_table() -> pd.DataFrame:
    """One row per survey: release day and expected annualised growth over the next two
    quarters, 200 x ln(level two quarters ahead / level in the current quarter)."""
    book = _open_workbook(raw_path("spf_indprod"))
    d = book.parse(book.sheet_names[0])
    d.index = pd.PeriodIndex.from_fields(year=d["YEAR"], quarter=d["QUARTER"], freq="Q")
    growth = 200 * np.log(d["INDPROD4"].astype(float) / d["INDPROD2"].astype(float))
    dates = release_dates()
    return pd.DataFrame({"released": dates, "growth_next_two_quarters": growth.reindex(dates.index)})


def known_at(v, last: pd.Period = LAST_DEV) -> pd.Series:
    """The newest survey published by the last day of month v."""
    v = month(str(v))
    if v > last:
        raise TestPeriodLocked(f"{v} is after {last}")
    t = spf_table()
    t = t[t["released"] <= v.end_time]
    if t.empty:
        raise ValueError("no survey with a known release date by then")
    return t.iloc[-1]

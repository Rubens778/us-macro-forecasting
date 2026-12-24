"""Realised growth, used only to score forecasts.

Release number: a vintage counts as a release when its last month is later than the
last month of the vintage before it. The third release of month m is the third such
vintage that contains m. Normally that is vintage m + 3. Frozen vintages (October and
November 2025) do not count.

Both ends of a growth rate come from the same vintage: the one that holds the chosen
release of month T + h. The base year therefore cancels.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .build import DEV_DIR
from .config import HORIZONS, LAST_DEV
from .vintages import RealTimeData

NUMBER = {"first": 1, "second": 2, "third": 3}


def release_vintages(ipt: pd.DataFrame) -> pd.PeriodIndex:
    last = pd.PeriodIndex([ipt[c].last_valid_index() for c in ipt.columns], freq="M")
    fresh = np.r_[True, last[1:] > last[:-1]]
    return ipt.columns[fresh]


def release_of(ipt: pd.DataFrame, m: pd.Period, number: int, releases=None) -> pd.Period | None:
    """Vintage that holds release `number` of month m, or None if not yet published."""
    releases = release_vintages(ipt) if releases is None else releases
    later = releases[releases > m]
    have = [c for c in later[: number + 6] if m in ipt.index and np.isfinite(ipt.at[m, c])]
    return have[number - 1] if len(have) >= number else None


def realised(ipt: pd.DataFrame, origins: dict, h: int, release: str, latest: pd.Series | None = None) -> pd.DataFrame:
    """One row per forecast date. origins maps forecast date v to T. Rows whose third
    release is not in `ipt` are missing for every kind of actual, so that all kinds
    are scored on the same dates."""
    if h not in HORIZONS:
        raise ValueError(f"h must be one of {HORIZONS}")
    releases = release_vintages(ipt)
    rows = []
    for v, T in origins.items():
        m = T + h
        third = release_of(ipt, m, 3, releases)
        value, source = np.nan, None
        if third is not None:
            if release == "latest":
                source, column = "latest", latest
            else:
                source = release_of(ipt, m, NUMBER[release], releases)
                column = ipt[source]
            value = 1200.0 / h * np.log(column[m] / column[T])
        rows.append((v, T, m, None if source is None else str(source), value))
    out = pd.DataFrame(rows, columns=["forecast_date", "T", "target_month", "actual_vintage", "actual"])
    return out.set_index("forecast_date")


def development_actuals(h: int, release: str = "third") -> pd.DataFrame:
    """Development dates only. A date is unscored (missing) when the third release of its
    target month came out after December 2014, so no test vintage is ever touched."""
    data = RealTimeData()
    ipt = data.vintages["ipt"]
    latest = pd.read_parquet(DEV_DIR / "ipt_latest.parquet").iloc[:, 0]
    latest.index = pd.PeriodIndex(latest.index, freq="M")
    origins = {v: ipt[v].last_valid_index() for v in data.forecast_dates()}
    assert max(origins) <= LAST_DEV
    return realised(ipt, origins, h, release, latest)

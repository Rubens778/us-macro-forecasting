"""What a forecaster could see at the end of a given month.

Forecast date v means the last calendar day of month v. By then every monthly file of
the Philadelphia Fed with label v has been published (production around the 15th,
prices around the middle, housing starts in the third or fourth week).

T is the last month of total industrial production in vintage v, normally v - 1.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .build import DEV_DIR
from .config import FIRST_FORECAST, LAST_DEV, SAMPLE_START, month
from .sources import MONTHLY_VINTAGE, QUARTERLY_VINTAGE
from .transforms import FEATURES, fill_single_gap, transform

SINGLE = {"h15_same_month": 0, "h15_previous_month": 1, "survey": 0}   # publication delay in months


class TestPeriodLocked(PermissionError):
    __test__ = False


def read_store(folder) -> tuple[dict, dict]:
    def read(name):
        t = pd.read_parquet(folder / f"{name}.parquet")
        t.index = pd.PeriodIndex(t.index, freq="M")
        return t
    vintages = {}
    for n in MONTHLY_VINTAGE + QUARTERLY_VINTAGE:
        t = read(n)
        t.columns = pd.PeriodIndex(t.columns, freq="M")
        vintages[n] = t
    return vintages, {n: read(n) for n in SINGLE}


def growth_target(ip: pd.Series, h: int) -> pd.Series:
    """1200/h x ln(IP[t+h] / IP[t]) by month t, from ONE vintage. Rows whose month t+h
    is not in the vintage stay missing; they are never filled."""
    ip = ip.reindex(pd.period_range(ip.index[0], ip.index[-1], freq="M"))
    return (1200.0 / h * np.log(ip.shift(-h) / ip)).rename(f"y{h}")


@dataclass
class Snapshot:
    """Everything known at forecast date v. The last row of X (month T) is the row to forecast from."""
    v: pd.Period
    T: pd.Period
    X: pd.DataFrame
    ip: pd.Series                       # production index in this vintage
    last_month: dict                    # series -> last month published by v
    used_vintage: dict                  # series -> label of the vintage that was used
    filled: dict = field(default_factory=dict)

    def y(self, h: int) -> pd.Series:
        """Training targets, from vintage v only. Missing for the last h rows."""
        return growth_target(self.ip, h).reindex(self.X.index)

    def training_rows(self, h: int) -> pd.DataFrame:
        """Rows with every feature and the target published."""
        return self.X.assign(target=self.y(h)).dropna()


class RealTimeData:
    """Development data by default. Test vintages need locked.open_test_inputs()."""

    def __init__(self, vintages: dict | None = None, single: dict | None = None, last: pd.Period = LAST_DEV):
        if vintages is None:
            vintages, single = read_store(DEV_DIR)
        self.vintages, self.single, self.last = vintages, single, last

    def _known(self, name: str, v: pd.Period) -> tuple[pd.Series, pd.Period] | None:
        """Column of the newest vintage labelled v or earlier, cut at its last value."""
        t = self.vintages[name]
        k = t.columns.searchsorted(v, side="right") - 1
        if k < 0:
            return None
        x = t.iloc[:, k]
        return x.loc[x.first_valid_index():x.last_valid_index()], t.columns[k]

    def forecast_dates(self, first: pd.Period = FIRST_FORECAST) -> list[pd.Period]:
        """Months with a new production release. October and November 2025 had none."""
        t = self.vintages["ipt"]
        last = t.apply(lambda c: c.last_valid_index())
        fresh = [c for a, c in zip(t.columns[:-1], t.columns[1:]) if last[c] != last[a]]
        return [c for c in fresh if first <= c <= self.last]

    def snapshot(self, v) -> Snapshot:
        v = month(str(v))
        if v > self.last:
            raise TestPeriodLocked(f"{v} is after {self.last}. Test inputs need locked.open_test_inputs().")
        if v < FIRST_FORECAST:
            raise ValueError(f"first usable forecast date is {FIRST_FORECAST}")
        known, used = {}, {}
        for name in MONTHLY_VINTAGE + QUARTERLY_VINTAGE:
            got = self._known(name, v)
            if got is not None:
                known[name], used[name] = got
        for name, delay in SINGLE.items():
            t = self.single[name]
            t = t.loc[t.index <= v - delay]
            for c in t.columns:
                x = t[c]
                known[c], used[c] = x.loc[x.first_valid_index():x.last_valid_index()], "not revised"
        if "lfc" in known:
            known["participation"] = (100 * known["lfc"] / known["pop"]).dropna()
            used["participation"] = used["lfc"]
        ip = known["ipt"]
        T = ip.index[-1]
        rows = pd.period_range(SAMPLE_START, T, freq="M", name="month")

        columns, filled = {}, {}
        for f in FEATURES:
            if f.series not in known:
                continue
            x = known[f.series]
            x = x.reindex(pd.period_range(x.index[0], x.index[-1], freq="M"))
            if f.series != "ipt":
                x, holes = fill_single_gap(x, positive=f.kind in ("growth", "log"))
                if holes:
                    filled[f.name] = holes
            z = transform(x, f.kind)
            # The newest value sits g months after T (negative: before). Every training
            # row t gets the value of month t + g, exactly as at the forecast date.
            g = z.index[-1].ordinal - T.ordinal
            z.index = z.index - g
            columns[f.name] = z.reindex(rows)
        X = pd.DataFrame(columns, index=rows)
        return Snapshot(v, T, X, ip, {k: s.index[-1] for k, s in known.items()}, used, filled)


def add_lags(X: pd.DataFrame, lags: int) -> pd.DataFrame:
    """Columns name, name_lag1 ... name_lag{lags}. Lags look backwards only."""
    parts = [X] + [X.shift(k).add_suffix(f"_lag{k}") for k in range(1, lags + 1)]
    return pd.concat(parts, axis=1)

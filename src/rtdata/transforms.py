"""One transformation per predictor, computed inside a single vintage.

Nothing is scaled, selected or combined here. Those steps belong to the models and
must be fitted inside each training window.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Feature:
    name: str
    series: str      # vintage table, or a column built from H.15 or the survey
    kind: str        # growth | change | level | log | survey
    reason: str


FEATURES = [
    Feature("ip_total", "ipt", "growth", "index with a trend and a changing base year; growth is free of both"),
    Feature("ip_manufacturing", "ipm", "growth", "same as total production"),
    Feature("capacity_total_change", "cut", "change", "percentage points; the change follows current activity"),
    Feature("capacity_mfg_level", "cum", "level", "bounded percentage; the level shows slack that may reverse"),
    Feature("payrolls", "employ", "growth", "trending level in thousands"),
    Feature("hours_total", "h", "growth", "trending index with a changing base year"),
    Feature("hours_goods", "hg", "growth", "trending index with a changing base year"),
    Feature("hours_services", "hs", "growth", "trending index with a changing base year"),
    Feature("unemployment_change", "ruc", "change", "very persistent rate; the change marks turning points"),
    Feature("housing_starts_log", "hstarts", "log", "returns to its mean, but is skewed"),
    Feature("housing_starts_growth", "hstarts", "growth", "latest direction of building"),
    Feature("money_m2", "m2", "growth", "trending level in dollars"),
    Feature("fed_funds_change", "fed_funds", "change", "very persistent rate"),
    Feature("treasury_10y_change", "gs10", "change", "very persistent rate"),
    Feature("spread_10y_1y", "spread_10y_1y", "level", "stationary; an inverted curve has preceded recessions"),
    Feature("spread_10y_3m", "spread_10y_3m", "level", "stationary; as above, with the bill rate"),
    Feature("survey_activity", "gacdfna", "survey", "diffusion index around zero; seasonal pattern removed inside the vintage"),
    Feature("survey_new_orders", "nocdfna", "survey", "as above"),
    Feature("survey_shipments", "shcdfna", "survey", "as above"),
    Feature("survey_employment", "necdfna", "survey", "as above"),
    Feature("survey_prices_paid", "ppcdfna", "survey", "as above"),
    Feature("survey_activity_expected", "gafdfna", "survey", "as above, six months ahead"),
    Feature("cpi", "pcpi", "growth", "monthly inflation; price levels trend"),
    Feature("cpi_core", "pcpix", "growth", "monthly inflation"),
    Feature("ppi", "pppi", "growth", "monthly inflation"),
    Feature("ppi_core", "pppix", "growth", "monthly inflation"),
    Feature("consumption", "rconm", "growth", "trending level in real dollars"),
    Feature("consumption_durables", "rcondm", "growth", "trending level in real dollars"),
    Feature("participation_change", "participation", "change", "persistent rate built as labour force / population"),
]
WIDE_ONLY = ["cpi", "cpi_core", "ppi", "ppi_core", "consumption", "consumption_durables", "participation_change"]
LONG = [f.name for f in FEATURES if f.name not in WIDE_ONLY]


def fill_single_gap(x: pd.Series, positive: bool) -> tuple[pd.Series, list[pd.Period]]:
    """Fill a ONE-month hole between two published predictor values, on a straight
    line (in logs for positive series). Needed for October 2025, when the household
    survey and the consumer prices were never collected. Both neighbours belong to
    the same vintage, so no later information enters. Never applied to the target."""
    hole = x.isna() & x.shift(1).notna() & x.shift(-1).notna()
    if not hole.any():
        return x, []
    z = np.log(x) if positive else x
    z = z.where(~hole, (z.shift(1) + z.shift(-1)) / 2)
    return (np.exp(z) if positive else z).where(hole, x), list(x.index[hole])


def transform(x: pd.Series, kind: str) -> pd.Series:
    """x must have one row per month without missing calendar months."""
    if kind == "growth":
        return 100 * np.log(x).diff()
    if kind == "change":
        return x.diff()
    if kind == "log":
        return np.log(x)
    if kind == "level":
        return x
    if kind == "survey":
        by_month = x.groupby(x.index.month).transform("mean")
        return x - by_month + x.mean()
    raise ValueError(kind)

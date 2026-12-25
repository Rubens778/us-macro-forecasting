"""Read the raw files into plain tables. No transformation happens here.

A vintage table has one row per observation month and one column per vintage
month (both are monthly pandas Periods). A cell is NaN when that vintage did not
contain that observation.
"""
from __future__ import annotations

import io
import re
import zipfile

import numpy as np
import pandas as pd

from .sources import BY_NAME, QUARTERLY_VINTAGE, raw_path

_EMPTY_PROPERTIES = (
    b'<?xml version="1.0" encoding="UTF-8"?><cp:coreProperties xmlns:cp='
    b'"http://schemas.openxmlformats.org/package/2006/metadata/core-properties"/>')


def _open_workbook(path) -> pd.ExcelFile:
    """Open an xlsx file. Some of the publisher's files carry a malformed
    "last modified" property that openpyxl rejects, so the document properties
    (which hold no data) are blanked in memory first."""
    out = io.BytesIO()
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(out, "w") as dst:
        for item in src.namelist():
            data = _EMPTY_PROPERTIES if item == "docProps/core.xml" else src.read(item)
            dst.writestr(item, data)
    out.seek(0)
    return pd.ExcelFile(out, engine="openpyxl")


def parse_vintage_label(label: str, name: str) -> pd.Period:
    """'IPT98M11' -> 1998-11, 'RUC65Q4' -> 1965-11 (middle month of the quarter)."""
    m = re.fullmatch(rf"{re.escape(name.upper())}(\d\d)([MQ])(\d\d?)", label.strip().upper())
    if not m:
        raise ValueError(f"unexpected column {label!r} in {name}")
    yy, kind, k = int(m[1]), m[2], int(m[3])
    year = 1900 + yy if yy >= 47 else 2000 + yy
    return pd.Period(year=year, month=k if kind == "M" else 3 * k - 1, freq="M")


def read_vintage_table(name: str) -> pd.DataFrame:
    book = _open_workbook(raw_path(name))
    if len(book.sheet_names) != 1:
        raise ValueError(f"{BY_NAME[name].filename}: expected one sheet, got {book.sheet_names}")
    d = book.parse(book.sheet_names[0], dtype=object)
    months = pd.PeriodIndex([pd.Period(str(x).replace(":", "-"), "M") for x in d.iloc[:, 0]], name="month")
    v = d.iloc[:, 1:]
    v = v.mask(v.isin(["#N/A", "NA", ""]))
    v = v.apply(pd.to_numeric, errors="raise").astype(float)
    v.index = months
    v.columns = pd.PeriodIndex([parse_vintage_label(c, name) for c in d.columns[1:]], name="vintage")
    if months.has_duplicates or v.columns.has_duplicates:
        raise ValueError(f"{name}: duplicate months or vintages")
    if not (months.is_monotonic_increasing and v.columns.is_monotonic_increasing):
        raise ValueError(f"{name}: months or vintages out of order")
    if name in QUARTERLY_VINTAGE and set(v.columns.month) - {2, 5, 8, 11}:
        raise ValueError(f"{name}: quarterly vintage outside the middle month")
    return v


def read_bos() -> pd.DataFrame:
    """Manufacturing Business Outlook Survey, not seasonally adjusted diffusion indexes."""
    d = pd.read_csv(raw_path("bos"))
    when = pd.to_datetime(d["DATE"], format="%b-%y")
    # two-digit years: 68 is 1968
    when = when.where(when.dt.year < 2050, when - pd.DateOffset(years=100))
    d.index = pd.PeriodIndex(when, freq="M", name="month")
    keep = [c for c in d.columns if c.endswith("dfna")]
    return d[keep].astype(float).sort_index()


def _read_h15(name: str) -> pd.DataFrame:
    path = raw_path(name)
    d = pd.read_csv(path, skiprows=5, na_values=["ND", "NA", "NC", ""])
    return d.set_index("Time Period")


def read_h15_daily() -> pd.DataFrame:
    d = _read_h15("h15_daily").astype(float)
    d.index = pd.DatetimeIndex(d.index, name="day")
    return d.sort_index()


def read_h15_monthly() -> pd.DataFrame:
    d = _read_h15("h15_monthly").astype(float)
    d.index = pd.PeriodIndex(d.index, freq="M", name="month")
    return d.sort_index()


def read_g17_release_dates() -> pd.DataFrame:
    """One row per G.17 (or G.12.3) release day with the month it is listed under."""
    text = re.sub(r"<[^>]+>", " ", raw_path("g17_dates").read_text(encoding="utf-8", errors="replace"))
    names = "January|February|March|April|May|June|July|August|September|October|November|December"
    days = re.findall(rf"\b(\d\d?)-({names})-(\d{{4}})", text)
    dt = pd.to_datetime([f"{d} {m} {y}" for d, m, y in days], format="%d %B %Y")
    out = pd.DataFrame({"released": dt.unique()}).sort_values("released", ignore_index=True)
    out["release_month"] = out["released"].dt.to_period("M")
    return out

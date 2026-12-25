"""Rebuild the dataset from the raw files.

    python -m rtdata.build

Checks every checksum, reads the Excel files once and writes two separate stores:

    data/built/development   nothing published after December 2014, except one file with
                             the latest revision of production for months up to 2014-11
    data/built/test_locked   everything; opened only through the functions in locked.py
"""
from __future__ import annotations

import hashlib
import json
import sys
import time

import numpy as np
import pandas as pd

from . import raw
from .config import LAST_DEV, LAST_VINTAGE, UNUSABLE_VINTAGES
from .download import check
from .sources import BUILT_DIR, MONTHLY_VINTAGE, QUARTERLY_VINTAGE

DEV_DIR, TEST_DIR = BUILT_DIR / "development", BUILT_DIR / "test_locked"


def _write(table: pd.DataFrame, path) -> None:
    out = table.copy()
    out.index = out.index.astype(str)
    out.columns = out.columns.astype(str)
    out.to_parquet(path)


def content_hash(table: pd.DataFrame) -> str:
    """Hash of the values, so that a later download can be compared by content."""
    h = hashlib.sha256()
    h.update("|".join(map(str, table.index)).encode())
    h.update("|".join(map(str, table.columns)).encode())
    h.update(np.round(table.to_numpy(float), 6).tobytes())
    return h.hexdigest()


def financial_months(daily: pd.DataFrame, monthly: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Yields of month m are averaged over the business days whose value was out by
    the end of m: the last observation of each month is published one day later, so it
    is left out, in every month alike."""
    ten = daily["RIFLGFCY10_N.B"]
    one = daily["RIFLGFCY01_N.B"]
    both = pd.DataFrame({"gs10": ten, "spread_10y_1y": ten - one}).dropna()
    m = both.index.to_period("M")
    is_last = pd.Series(m, index=both.index).ne(pd.Series(m, index=both.index).shift(-1))
    same_month = both[~is_last.to_numpy()].groupby(m[~is_last.to_numpy()]).mean()
    previous = pd.DataFrame({"fed_funds": monthly["RIFSPFF_N.M"],
                             "spread_10y_3m": monthly["RIFLGFCY10_N.M"] - monthly["RIFSGFSM03_N.M"]})
    return {"h15_same_month": same_month, "h15_previous_month": previous}


def main() -> int:
    started = time.time()
    problems = check()
    if problems:
        print("\n".join(problems))
        return 1
    for d in (DEV_DIR, TEST_DIR):
        d.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name in MONTHLY_VINTAGE + QUARTERLY_VINTAGE:
        t = raw.read_vintage_table(name)
        t = t.loc[:, t.columns <= LAST_VINTAGE].dropna(axis=1, how="all")
        t = t.drop(columns=[c for c in UNUSABLE_VINTAGES.get(name, []) if c in t.columns])
        hashes[name] = content_hash(t)
        _write(t, TEST_DIR / f"{name}.parquet")
        early = t.loc[:, t.columns <= LAST_DEV]
        _write(early.loc[early.index <= LAST_DEV], DEV_DIR / f"{name}.parquet")
        if name == "ipt":
            latest = t[[LAST_VINTAGE]]
            _write(latest.loc[latest.index < LAST_DEV], DEV_DIR / "ipt_latest.parquet")
        print(f"{name:8s} {t.shape[1]:4d} vintages {t.columns[0]} to {t.columns[-1]}", flush=True)
    single = financial_months(raw.read_h15_daily(), raw.read_h15_monthly())
    single["survey"] = raw.read_bos()
    for name, t in single.items():
        t = t.loc[t.index <= LAST_VINTAGE]
        hashes[name] = content_hash(t)
        _write(t, TEST_DIR / f"{name}.parquet")
        _write(t.loc[t.index <= LAST_DEV], DEV_DIR / f"{name}.parquet")
    (BUILT_DIR / "content_hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(f"dataset {hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]}"
          f" built in {time.time() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Check the STRUCTURE of the test period without showing any value or any actual.

    python scripts/check_test_inputs.py

Prints only months, row counts and pass or fail: which month each series had reached,
which forecast dates can be scored, and whether changing later data changes a feature.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from leak_tools import corrupt_after, same_features  # noqa: E402
from rtdata.actuals import release_of, release_vintages  # noqa: E402
from rtdata.config import FIRST_TEST, HORIZONS, LAST_VINTAGE  # noqa: E402
from rtdata.locked import open_test_inputs  # noqa: E402


def main() -> int:
    data = open_test_inputs(this_is_the_final_test=True)
    ipt = data.vintages["ipt"]
    dates = data.forecast_dates(FIRST_TEST)
    print(f"forecast dates with a new production release: {len(dates)}, {dates[0]} to {dates[-1]}")
    releases = release_vintages(ipt)
    origin = {v: ipt[v].last_valid_index() for v in dates}
    for h in HORIZONS:
        ok = [v for v in dates if release_of(ipt, origin[v] + h, 3, releases) is not None]
        print(f"h={h:2d}: {len(ok)} dates can be scored on the third release, {ok[0]} to {ok[-1]}")
    normal = {}
    odd = []
    for v in dates:
        s = data.snapshot(v)
        lags = {k: v.ordinal - m.ordinal for k, m in s.last_month.items()}
        for k, lag in lags.items():
            normal.setdefault(k, []).append(lag)
        if not np.isfinite(s.X.iloc[-1].to_numpy()).all():
            odd.append(str(v))
        if s.filled:
            print(f"{v}: one-month hole filled in", sorted(s.filled)) if v == dates[-1] else None
    for k in list(data.vintages) + ["participation"]:
        lag = np.array(normal[k])
        base = np.bincount(lag).argmax()
        print(f"{k:14s} usual delay {base}, other delays:",
              {str(v): int(x) for v, x in zip(dates, lag) if x != base} if k not in ("ruc", "m2") else
              {int(x): int((lag == x).sum()) for x in np.unique(lag)})
    print("forecast rows with a missing feature:", odd or "none")
    s = data.snapshot(FIRST_TEST)
    print("training rows at", FIRST_TEST, {h: len(s.training_rows(h)) for h in HORIZONS})
    rng = np.random.default_rng(0)
    bad = [str(v) for v in dates if not same_features(data.snapshot(v), corrupt_after(data, v, rng).snapshot(v))]
    print(f"leakage check on {len(dates)} test dates up to {LAST_VINTAGE}:", "FAILED " + str(bad) if bad else "passed")
    return 1 if bad or odd else 0


if __name__ == "__main__":
    sys.exit(main())

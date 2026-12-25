"""Tables of the descriptions fixed in EXPERIMENT_PLAN.md, from saved forecasts. Fits nothing.

    python scripts/analyse.py       writes results/breakdown.csv and results/hindsight_scores.csv

Written and committed before the test was run.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from forecasting import scores  # noqa: E402
from rtdata.config import HORIZONS  # noqa: E402

RESULTS = ROOT / "results"
COVID = ("2020-03", "2021-06")
RELEASES = ("third", "latest")


def recession_months() -> pd.PeriodIndex:
    """Months after each NBER peak up to and including the trough."""
    d = pd.read_csv(ROOT / "data" / "nber_recessions.csv")
    return pd.PeriodIndex([m for p, t in zip(d.peak, d.trough) for m in pd.period_range(pd.Period(p, "M") + 1, t, freq="M")], freq="M")


def save_development_actuals() -> None:
    """Needs the built data. Without them, the saved files are used."""
    from rtdata.actuals import development_actuals
    from rtdata.build import DEV_DIR
    if (DEV_DIR / "ipt.parquet").exists():
        for r in RELEASES:
            for h in HORIZONS:
                development_actuals(h, r).round(6).to_csv(RESULTS / f"development_actuals_{r}_h{h}.csv", lineterminator="\n")


def actuals(period: str, release: str, h: int) -> pd.DataFrame:
    a = pd.read_csv(RESULTS / f"{period}_actuals_{release}_h{h}.csv")
    for c in ("forecast_date", "T", "target_month"):
        a[c] = pd.PeriodIndex(a[c], freq="M")
    return a.set_index("forecast_date")


def groups(a: pd.DataFrame, h: int) -> dict[str, pd.Series]:
    """Which forecast dates belong to each description."""
    covid = scores.touches(a.index, a["T"], h, *COVID)
    recession = a["target_month"].isin(recession_months())
    out = {"all": pd.Series(True, a.index), "without 2020-03 to 2021-06": ~covid, "only 2020-03 to 2021-06": covid,
           "target month in a recession": recession, "target month not in a recession": ~recession}
    if "shutdown_2025" in a:
        out["without the 2025 shutdown months"] = ~a["shutdown_2025"].astype(bool)
    return out


def breakdown() -> pd.DataFrame:
    parts = []
    for period in ("development", "test"):
        path = RESULTS / f"{period}_forecasts.csv"
        if not path.exists():
            continue
        f = scores.read_forecasts(path)
        for release in RELEASES:
            for h in HORIZONS:
                a = actuals(period, release, h)
                for name, keep in groups(a, h).items():
                    if (keep & a["actual"].notna()).sum() > h + 5:           # too few dates say nothing
                        t = scores.table(f, a["actual"], h, keep).rename_axis("model").reset_index()
                        parts.append(t.assign(period=period, release=release, horizon=h, group=name))
    t = pd.concat(parts)
    first = ["period", "release", "horizon", "group", "model"]
    return t[first + [c for c in t if c not in first]].round(6)


def hindsight() -> pd.DataFrame:
    """RMSE of the same models with real-time numbers and with today's numbers, on the same dates and actual values."""
    late, rows = scores.read_forecasts(RESULTS / "hindsight_forecasts.csv"), []
    for period in ("development", "test"):
        real = scores.read_forecasts(RESULTS / f"{period}_forecasts.csv")
        for release in RELEASES:
            for h in HORIZONS:
                a = actuals(period, release, h)
                covid = scores.touches(a.index, a["T"], h, *COVID)
                for name, keep in {"all": pd.Series(True, a.index), "without 2020-03 to 2021-06": ~covid}.items():
                    if period == "development" and name != "all":
                        continue
                    y = a["actual"][keep].dropna()
                    for m in real[h].columns:
                        x, z = (float(np.sqrt(((f[h][m].reindex(y.index) - y) ** 2).mean())) for f in (real, late))
                        rows.append((period, release, h, name, m, len(y), x, z, 100 * (z / x - 1)))
    return pd.DataFrame(rows, columns=["period", "release", "horizon", "group", "model", "n", "rmse_real_time", "rmse_hindsight",
                                       "change_percent"]).round(6)


if __name__ == "__main__":
    save_development_actuals()
    breakdown().to_csv(RESULTS / "breakdown.csv", index=False, lineterminator="\n")
    print("results/breakdown.csv")
    if (RESULTS / "hindsight_forecasts.csv").exists():
        hindsight().to_csv(RESULTS / "hindsight_scores.csv", index=False, lineterminator="\n")
        print("results/hindsight_scores.csv")

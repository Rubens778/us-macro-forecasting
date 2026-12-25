"""Describe the DEVELOPMENT data. Writes data/description/development.json.

    python -m rtdata.describe
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .actuals import development_actuals
from .config import FIRST_FORECAST, FIRST_WIDE, HORIZONS, LAST_DEV
from .sources import ROOT
from .transforms import LONG
from .vintages import RealTimeData

OUT = ROOT / "data" / "description" / "development.json"


def recession_months() -> pd.PeriodIndex:
    """Months after each NBER peak up to and including the trough. For evaluation only:
    the dates were announced long after the fact."""
    d = pd.read_csv(ROOT / "data" / "nber_recessions.csv")
    months = [m for p, t in zip(d.peak, d.trough) for m in pd.period_range(pd.Period(p, "M") + 1, t, freq="M")]
    return pd.PeriodIndex(months, freq="M")


def horizon_summary(h: int) -> dict:
    kinds = {k: development_actuals(h, k) for k in ("first", "third", "latest")}
    a = pd.DataFrame({k: d["actual"] for k, d in kinds.items()}).dropna()
    target = kinds["third"].loc[a.index, "target_month"]
    rec = recession_months()
    r3, rl = a["third"] - a["first"], a["latest"] - a["third"]
    zero = (a["first"].round(9) == 0) | (a["third"].round(9) == 0)
    strict = np.sign(a["first"].round(9)) * np.sign(a["third"].round(9)) < 0
    return {
        "scored_forecast_dates": len(a), "first": str(a.index[0]), "last": str(a.index[-1]),
        "unscored_at_the_end": int(kinds["third"]["actual"].isna().sum()),
        "mean_third": a["third"].mean(), "std_third": a["third"].std(),
        "revision_first_to_third": {"mean": r3.mean(), "mean_absolute": r3.abs().mean(),
                                    "rms": (r3 ** 2).mean() ** .5, "correlation": a["first"].corr(a["third"])},
        "revision_third_to_latest": {"mean": rl.mean(), "mean_absolute": rl.abs().mean(),
                                     "rms": (rl ** 2).mean() ** .5, "correlation": a["third"].corr(a["latest"])},
        "opposite_signs_first_third": float(strict.mean()),
        "first_or_third_exactly_zero": float(zero.mean()),
        "opposite_signs_third_latest": float((np.sign(a["third"].round(9)) * np.sign(a["latest"].round(9)) < 0).mean()),
        "share_positive_third": float((a["third"].round(9) > 0).mean()),
        "share_target_month_in_recession": float(target.isin(rec).mean()),
        "target_months_in_recession": int(target.isin(rec).sum()),
    }


def training_rows() -> list[dict]:
    data, out = RealTimeData(), []
    for v in (FIRST_FORECAST, FIRST_WIDE, LAST_DEV):
        s = data.snapshot(v)
        for label, cols in (("long", LONG), ("all", list(s.X.columns))):
            row = {"forecast_date": str(v), "features": label, "n_features": len(cols), "T": str(s.T)}
            for h in HORIZONS:
                r = s.X[cols].assign(target=s.y(h)).dropna()
                row[f"rows_h{h}"], row["first_row"] = len(r), str(r.index[0])
            out.append(row)
    return out


def main() -> None:
    result = {"units": "annualised percentage points, 1200/h x ln(IP[T+h]/IP[T])",
              "period": f"forecast dates {FIRST_FORECAST} to {LAST_DEV}",
              "forecast_dates": len(RealTimeData().forecast_dates()),
              "horizons": {str(h): horizon_summary(h) for h in HORIZONS},
              "training_rows": training_rows()}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2, default=float) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()

"""The locked box: the only door to the test period (forecast dates from 2015-01).

Freeze models, settings and the headline horizon in a committed file first. Then open
the box once. Every opening of the actuals is written to results/test_openings.csv.
"""
from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from .actuals import realised
from .build import TEST_DIR
from .config import FIRST_TEST, LAST_VINTAGE
from .sources import ROOT
from .vintages import RealTimeData, TestPeriodLocked, read_store

LOG = ROOT / "results" / "test_openings.csv"
# Months whose third release was late, or whose source data were collected late or not at
# all, in the 2025 shutdown. The Philadelphia Fed's own file leaves these third-release
# values empty. They are flagged here, so results can be shown with and without them.
SHUTDOWN_2025 = pd.period_range("2025-07", "2025-11", freq="M")


def open_test_inputs(this_is_the_final_test: bool = False) -> RealTimeData:
    """Vintages for forecast dates after 2014. They contain realised production of
    earlier test months, so they are locked too."""
    if this_is_the_final_test is not True:
        raise TestPeriodLocked("Pass this_is_the_final_test=True, and only for the final test.")
    vintages, single = read_store(TEST_DIR)
    return RealTimeData(vintages, single, last=LAST_VINTAGE)


def open_test_actuals(h: int, release: str = "third", this_is_the_final_test: bool = False,
                      reason: str = "") -> pd.DataFrame:
    """Realised growth for the test dates."""
    if this_is_the_final_test is not True or not reason.strip():
        raise TestPeriodLocked("Pass this_is_the_final_test=True and a reason. The opening is logged.")
    LOG.parent.mkdir(exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", encoding="utf-8") as f:
        if new:
            f.write("opened_utc,horizon,release,reason\n")
        f.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M},{h},{release},{reason.replace(',', ';')}\n")
    data = open_test_inputs(this_is_the_final_test=True)
    ipt = data.vintages["ipt"]
    origins = {v: ipt[v].last_valid_index() for v in data.forecast_dates(FIRST_TEST)}
    out = realised(ipt, origins, h, release, ipt[LAST_VINTAGE])
    out["shutdown_2025"] = out["target_month"].isin(SHUTDOWN_2025)
    return out

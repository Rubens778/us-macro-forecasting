"""Fixed choices. Changing one of these changes the experiment."""
from __future__ import annotations

import pandas as pd


def month(text: str) -> pd.Period:
    return pd.Period(text, freq="M")


HORIZONS = (1, 3, 6, 12)
HEADLINE_HORIZON = 3

FIRST_FORECAST = month("1983-07")   # first vintage of total capacity utilisation
FIRST_WIDE = month("1998-11")       # first monthly vintage of prices, consumption, participation
LAST_DEV = month("2014-12")
FIRST_TEST = month("2015-01")
LAST_VINTAGE = month("2026-11")     # last vintage in the downloaded files
SAMPLE_START = month("1959-01")     # rows before this month are never used

# Vintages the loader skips. It then uses the vintage before, which is older but real.
# 2019-02: BEA published December 2018 consumption on 1 March 2019, but the file already
#          shows it in the February 2019 vintage. Using it would be a leak.
# 1999-11 and 2004-01: after a benchmark revision only a short history was available
#          (from 1992 or 1997, and from 1990), which would leave too few training rows.
_CONSUMPTION = [month("1999-11"), month("2004-01"), month("2019-02")]
UNUSABLE_VINTAGES = {"rconm": _CONSUMPTION, "rcondm": _CONSUMPTION}

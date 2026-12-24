"""Every external file the project uses: address, local name and role.

No file comes from FRED, the FRED API or FRED-MD. Their terms restrict caching
and any use connected with training machine learning systems.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw_realtime"      # ignored by git
BUILT_DIR = ROOT / "data" / "built"           # ignored by git
MANIFEST = ROOT / "data" / "manifest.json"    # tracked: address, date, size, SHA-256

PHIL = "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data"
RTDSM = f"{PHIL}/real-time-data/data-files/xlsx"
H15 = ("https://www.federalreserve.gov/datadownload/Output.aspx?rel=H15&series={key}"
       "&lastobs=&from=&to=&filetype=csv&label=include&layout=seriescolumn&type=package")


@dataclass(frozen=True)
class Source:
    name: str
    filename: str
    url: str
    provider: str


def _rt(name: str, freq: str) -> Source:
    f = f"{name}{freq}vMd.xlsx"
    return Source(name, f, f"{RTDSM}/{f}?sc_lang=en", "Philadelphia Fed RTDSM")


# One file per variable. Rows are observation months, columns are vintages.
MONTHLY_VINTAGE = ["ipt", "ipm", "cut", "cum", "employ", "h", "hg", "hs", "hstarts",
                   "lfc", "pop", "pcpi", "pcpix", "pppi", "pppix", "rconm", "rcondm"]
QUARTERLY_VINTAGE = ["ruc", "m2"]

SOURCES: list[Source] = (
    [_rt(n, "M") for n in MONTHLY_VINTAGE]
    + [_rt(n, "Q") for n in QUARTERLY_VINTAGE]
    + [
        Source("ipt_releases", "ipt_first_second_third.xlsx",
               f"{RTDSM}/ipt_first_second_third.xlsx?sc_lang=en", "Philadelphia Fed RTDSM"),
        Source("bos", "bos_history.csv",
               f"{PHIL}/MBOS/Historical-Data/Data-Series/bos_history.csv?sc_lang=en",
               "Philadelphia Fed MBOS"),
        Source("spf_indprod", "Median_INDPROD_Level.xlsx",
               f"{PHIL}/survey-of-professional-forecasters/data-files/files/Median_INDPROD_Level.xlsx?sc_lang=en",
               "Philadelphia Fed SPF"),
        Source("spf_dates", "spf-release-dates.txt",
               f"{PHIL}/survey-of-professional-forecasters/spf-release-dates.txt?sc_lang=en",
               "Philadelphia Fed SPF"),
        Source("h15_daily", "h15_treasury_daily.csv",
               H15.format(key="bf17364827e38702b42a58cf8eaa3f78"), "Federal Reserve Board H.15"),
        Source("h15_monthly", "h15_monthly_averages.csv",
               H15.format(key="d7e27b7b09a3a7feae95b9c61781fcd8"), "Federal Reserve Board H.15"),
        Source("g17_dates", "g17_release_dates.html",
               "https://www.federalreserve.gov/releases/g17/release_dates.htm",
               "Federal Reserve Board G.17"),
    ]
)
BY_NAME = {s.name: s for s in SOURCES}


def raw_path(name: str) -> Path:
    return RAW_DIR / BY_NAME[name].filename

# Data

Real-time data for forecasting US industrial production growth. For every forecast date the loader returns only numbers
that had been published by then. All files were downloaded on 24 December 2026.

No file comes from FRED, the FRED API or FRED-MD. Raw files and the built dataset are not in the repository; the
download script fetches them and compares them with the SHA-256 sums in `manifest.json`.

```
pip install -r requirements-data.txt
python scripts/build_dataset.py        # download what is missing, check, rebuild, describe
python -m pytest tests -q              # all data tests
```

The publishers update most files every month, so a later download will have other checksums. The script then stops.
Older vintages should not change; `data/built/content_hashes.json` holds one hash per table, cut at vintage 2026-11,
to compare content.

## Sources and terms

| Source | Used for | Terms |
|---|---|---|
| [Philadelphia Fed, Real-Time Data Set for Macroeconomists](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/real-time-data-set-for-macroeconomists) | target and 19 vintage tables | "may be used by macroeconomic researchers to verify empirical results, to analyze policy, or to forecast"; [site terms](https://www.philadelphiafed.org/about-us/privacy-notice): "for informational, educational, and research purposes only" |
| [Philadelphia Fed, Manufacturing Business Outlook Survey](https://www.philadelphiafed.org/surveys-and-data/regional-economic-analysis/manufacturing-business-outlook-survey) | six survey predictors | same site terms |
| [Philadelphia Fed, Survey of Professional Forecasters](https://www.philadelphiafed.org/surveys-and-data/indprod) | side comparison only | same site terms |
| [Federal Reserve Board, H.15](https://www.federalreserve.gov/releases/h15/) and [G.17 release dates](https://www.federalreserve.gov/releases/g17/release_dates.htm) | interest rates; check of release days | [disclaimer](https://www.federalreserve.gov/disclaimer.htm): "in the public domain and may be copied and distributed without permission", unless otherwise indicated |
| [NBER business cycle dates](https://www.nber.org/research/data/us-business-cycle-expansions-and-contractions) | recession months, for evaluation only | no data terms found on the page; ten pairs of dates typed into `nber_recessions.csv` |

The Philadelphia Fed terms do not mention redistribution, so its files are not redistributed here. The Board announced
that the ready-made H.15 packages used by the script end on 31 March 2027. After that, only the full XML file remains.

## Forecast date

**The forecast is made on the last day of month v.** Every monthly file of the Philadelphia Fed labelled v has been
published by then: jobs at the start of the month, production, prices and capacity around the middle, housing starts in
the third or fourth week. An earlier day would not work for housing starts, whose exact days are not documented.

T is the last month of total industrial production in vintage v. It is v - 1 on all 378 development dates. The Federal
Reserve's list of release days confirms a production release inside every one of these months.

There was no production release in October and November 2025. These two months are not forecast dates, because they
would repeat the forecast of September 2025.

## Target

`1200/h x ln(IP[T+h] / IP[T])`, in annualised percentage points, for h = 1, 3, 6, 12. **The headline horizon is h = 3.**

- Both values come from the same vintage, so a change of base year cancels.
- **Third release (main):** a vintage counts as a release if its last month is later than in the vintage before. The third
  release of month m is the third such vintage that contains m, normally vintage m + 3.
- **Latest vintage (robustness):** vintage 2026-11, on the same forecast dates.
- For h = 1 our first, second and third releases agree with the publisher's own file on all 375 scored development dates.
- Training targets come from vintage v only. The last h rows have no target and are never filled.

Three checks by hand, h = 3:

| Forecast date | T | Target month | Vintage | IP[T] | IP[T+3] | 400 x ln(ratio) |
|---|---|---|---|---|---|---|
| 1990-10 | 1990-09 | 1990-12 | 1991-03 | 110.6 | 107.2 | -12.490 |
| 2005-10 | 2005-09 | 2005-12 | 2006-03 | 107.2 | 110.4 | 11.766 |
| 2008-11 | 2008-10 | 2009-01 | 2009-04 | 106.2 | 100.3 | -22.863 |

In the second row the base year changed: IP for 2005-09 was 118.0 in vintage 2005-10. Mixing the two vintages would
give -26.6 instead of 11.8.

## Predictors

"Delay" is the number of months between the forecast date and the newest observation. Each predictor is transformed
inside its vintage. Nothing is scaled, selected or combined.

| Predictor | File | First vintage | Delay | Transformation |
|---|---|---|---|---|
| ip_total, ip_manufacturing | IPT, IPM | 1962-11 | 1 | 100 x log change |
| capacity_total_change | CUT | 1983-07 | 1 | change |
| capacity_mfg_level | CUM | 1979-08 | 1 | level |
| payrolls | EMPLOY | 1964-12 | 1 | 100 x log change |
| hours_total, hours_goods, hours_services | H, HG, HS | 1971-09 | 1 | 100 x log change |
| unemployment_change | RUC, quarterly vintages | 1965-11 | 1 to 3 (up to 5 after the 2025 shutdown) | change |
| housing_starts_log, housing_starts_growth | HSTARTS | 1968-02 | 1 | log; 100 x log change |
| money_m2 | M2, quarterly vintages | 1971-05 | 1 to 4 | 100 x log change |
| fed_funds_change, spread_10y_3m | H.15 monthly means | not revised | 1 | change; level |
| treasury_10y_change, spread_10y_1y | H.15 daily | not revised | 0 | change; level |
| survey_* (6) | Business Outlook Survey, not seasonally adjusted | not revised | 0 | seasonal pattern removed inside the vintage |
| cpi, cpi_core, ppi, ppi_core | PCPI, PCPIX, PPPI, PPPIX | 1998-11 | 1 | 100 x log change |
| consumption, consumption_durables | RCONM, RCONDM | 1998-11 | 2 | 100 x log change |
| participation_change | LFC / POP | 1998-11 | 1 | change |

The reason for each transformation is in `src/rtdata/transforms.py`.

**Different delays.** If the newest value of a series is g months after T, every training row t uses the value of month
t + g. Training rows therefore see the same delays as the forecast row.

**Daily yields.** The yield of a day is published on the next business day. The monthly mean leaves out the last
trading day of each month, so it uses only published numbers.

**Survey.** The adjusted version is revised every January, so the unadjusted one is used. Calendar-month means are
computed only on months known at the forecast date.

## Special cases

| Case | What the loader does |
|---|---|
| Consumption, vintage 2019-02 | Skipped. The file shows December 2018, but [BEA published it on 1 March 2019](https://www.bea.gov/news/2019/personal-income-and-outlays-december-2018-personal-income-january-2019). Using it would be a leak |
| Consumption, vintages 1999-11 and 2004-01 | Skipped, because their history starts in 1990 or later. The vintage before is used |
| Shutdown 1995-96 | Housing starts one month later than usual in vintages 1995-12 and 1996-01 |
| Shutdown October 2013 | Production came out on 28 October, inside the month. Housing starts stop at 2013-08 until vintage 2013-12 |
| Producer prices 2004 | One month later than usual in vintages 2004-02 to 2004-04 |
| Shutdown 2018-19 | Housing starts one month later in 2019-01 and 2019-02, consumption in 2019-02 to 2019-04. Production on time |
| Shutdown 2025 | No forecast dates in October and November. Later delays are read from each vintage. Target months 2025-07 to 2025-11 are flagged, because the publisher leaves their third release empty |
| October 2025 | Consumer prices and the household survey were never collected. This one-month hole is filled on a straight line between its two published neighbours, for predictors only |
| Production history | Starts in 1919, 1967, 1969, 1970 or 1947, depending on the vintage. Training rows shrink in 1997 and grow back in 1998-11 |
| Producer prices 2014 | New classification system; the publisher replaced vintages from 2014-02 |

M1 is left out: a new definition made it jump in 2020.

## Periods

| | Forecast dates | Scored: h = 1 | h = 3 | h = 6 | h = 12 |
|---|---|---|---|---|---|
| Development | 1983-07 to 2014-12 (378) | 375 | 373 | 370 | 364 |
| Final test | 2015-01 to 2026-11 (141) | 138 | 136 | 133 | 129 |

A development date is left unscored if the third release of its target month came out after December 2014. The last
scorable test dates are 2026-08, 2026-06, 2026-03 and 2025-09.

Training rows (h = 3): 180 at the first forecast date 1983-07 with 22 predictors; 294 at 1998-11, when seven more
predictors join (364 without them); 487 at 2014-12.

**Lock.** `RealTimeData()` reads a store without any test vintage and refuses later dates. Test inputs and actuals
exist only behind `src/rtdata/locked.py`, which needs `this_is_the_final_test=True` and, for actuals, a written reason.
Each opening of the actuals is logged in `results/test_openings.csv`.

## Development data in numbers

Growth in annualised points, forecast dates from 1983-07. Full table: `description/development.json`.

| | h = 1 | h = 3 | h = 6 | h = 12 |
|---|---|---|---|---|
| Standard deviation of growth, third release | 7.52 | 5.19 | 4.42 | 3.61 |
| Root mean square revision, first to third release | 3.29 | 1.35 | 0.72 | 0.37 |
| Root mean square revision, third release to latest | 4.08 | 2.38 | 1.83 | 1.42 |
| First and third release have opposite signs | 8.8% | 4.8% | 2.2% | 1.9% |
| Growth is positive, third release | 64.8% | 76.9% | 80.8% | 85.5% |
| Target month in a recession | 9.1% | 9.1% | 9.2% | 9.3% |

"Always up" is therefore right in 76.9% of the headline cases. Any direction score must be read against that.

## Limits

- The survey and the interest rates come from today's files. Their publishers describe no revisions of the unadjusted
  survey or of past yields, but we have no old copies to prove it.
- Survey release days (third Thursday) are documented for recent years; for the 1980s they are assumed.
- Except for production, labels are trusted to mean "published by the end of that month". The consumption case of
  2019 shows that a label can be wrong. The other shutdown dates were compared with the documentation, not with every
  original press release.
- Unemployment and money have quarterly vintages, so they are usually up to three or four months old.
- The production index is stored with one decimal place, so growth over one month carries a rounding error of up to about
  1.2 annualised points when the index is near 100.
- The development period contains three recessions with 34 target months. Results by recession rest on few cases.

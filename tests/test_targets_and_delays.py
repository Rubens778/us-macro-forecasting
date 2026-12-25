import math

import numpy as np
import pandas as pd
import pytest

from rtdata.actuals import development_actuals, realised, release_of, release_vintages
from rtdata.config import HORIZONS, month
from rtdata.transforms import fill_single_gap
from rtdata.vintages import growth_target


@pytest.mark.parametrize("v, T, target, vintage, start, end", [
    # numbers read by eye from iptMvMd.xlsx, columns IPT91M3, IPT06M3 and IPT09M4
    ("1990-10", "1990-09", "1990-12", "1991-03", 110.6, 107.2),
    ("2005-10", "2005-09", "2005-12", "2006-03", 107.2, 110.4),   # base year changed in between
    ("2008-11", "2008-10", "2009-01", "2009-04", 106.2, 100.3),
])
def test_actuals_by_hand(data, v, T, target, vintage, start, end):
    row = development_actuals(3).loc[month(v)]
    assert (str(row["T"]), str(row["target_month"]), row["actual_vintage"]) == (T, target, vintage)
    assert row["actual"] == pytest.approx(400 * math.log(end / start), abs=1e-9)


@pytest.mark.parametrize("release, column", [("first", 1), ("second", 2), ("third", 3)])
def test_one_month_actuals_agree_with_the_publisher(data, release, column):
    from rtdata.raw import _open_workbook
    from rtdata.sources import raw_path
    if not raw_path("ipt_releases").exists():
        pytest.skip("raw files not present")
    book = _open_workbook(raw_path("ipt_releases"))
    d = book.parse(book.sheet_names[1], header=None)
    d = d[d[0].astype(str).str.fullmatch(r"\d{4}:\d\d")]
    official = pd.Series(pd.to_numeric(d[column], errors="coerce").to_numpy(float),
                         index=pd.PeriodIndex(d[0].str.replace(":", "-"), freq="M"))
    ours = development_actuals(1, release).dropna().set_index("target_month")["actual"]
    ours = 100 * (np.exp(ours / 1200) ** 12 - 1)      # the publisher compounds instead of using logs
    assert len(ours) == 375
    assert (ours - official.reindex(ours.index)).abs().max() < 1e-3


def test_target_rows_and_no_filling(data):
    for v in ("1983-07", "1996-01", "2013-10", "2014-12"):
        s = data.snapshot(v)
        for h in HORIZONS:
            y = s.y(h)
            assert y.iloc[-h:].isna().all() and y.iloc[-h - 1:-h].notna().all()
            t = s.T - h - 7
            assert y[t] == pytest.approx(1200 / h * math.log(s.ip[t + h] / s.ip[t]))


def test_a_missing_production_month_stays_missing():
    ip = pd.Series([100, 101, np.nan, 103, 104.0], index=pd.period_range("2000-01", periods=5, freq="M"))
    assert growth_target(ip, 1).isna().tolist() == [False, True, True, False, True]


def test_T_is_the_month_before_the_forecast_date(data):
    for v in data.forecast_dates():
        assert data.vintages["ipt"][v].last_valid_index() == v - 1


def test_known_release_delays(data):
    def last(v, name):
        return str(data.snapshot(v).last_month[name])
    # 2013 shutdown: September and October housing starts came out on 18 December
    assert [last(v, "hstarts") for v in ("2013-09", "2013-10", "2013-11", "2013-12")] == \
        ["2013-08", "2013-08", "2013-08", "2013-11"]
    assert last("1995-12", "hstarts") == "1995-10"
    # producer prices, change of industry classification in early 2004
    assert [last(v, "pppi") for v in ("2004-01", "2004-02", "2004-04", "2004-05")] == \
        ["2003-12", "2003-12", "2004-02", "2004-04"]
    # consumption is collected in mid-month, before the release at the end of the month
    assert last("2010-06", "rconm") == "2010-04"
    # skipped vintages with a short history: the vintage before is used
    assert last("1999-11", "rconm") == "1999-08" and last("2004-01", "rconm") == "2003-10"
    # quarterly vintages: the May column is still the newest one in July
    s = data.snapshot("2010-07")
    assert str(s.used_vintage["ruc"]) == "2010-05" and str(s.last_month["ruc"]) == "2010-04"
    assert last("2010-07", "gs10") == "2010-07" and last("2010-07", "fed_funds") == "2010-06"
    assert last("2010-07", "gacdfna") == "2010-07"


def test_training_rows_use_the_same_delays_as_the_forecast_row(data):
    s = data.snapshot("2010-07")
    ruc = data.vintages["ruc"][month("2010-05")]
    t = month("2005-03")                       # T = 2010-06 sees April 2010, so 2005-03 sees January 2005
    assert s.X.at[t, "unemployment_change"] == pytest.approx(ruc[t - 2] - ruc[t - 3])
    assert s.X.at[s.T, "unemployment_change"] == pytest.approx(ruc[month("2010-04")] - ruc[month("2010-03")])


def test_growth_does_not_depend_on_the_base_year(data):
    ip = data.vintages["ipt"]
    a = growth_target(ip[month("2005-11")].dropna(), 1)
    b = growth_target(ip[month("2005-11")].dropna() * 0.9, 1)
    pd.testing.assert_series_equal(a, b)


def test_frozen_vintages_are_not_releases():
    m = pd.period_range("2020-01", "2020-08", freq="M")
    full = pd.Series(np.arange(100.0, 108.0), index=m)
    # column 2020-05 repeats 2020-04; column 2020-06 brings two new months
    ends = {"2020-03": "2020-02", "2020-04": "2020-03", "2020-05": "2020-03", "2020-06": "2020-05",
            "2020-07": "2020-06", "2020-08": "2020-07"}
    t = pd.DataFrame({month(v): full.loc[:e] for v, e in ends.items()}, index=m)
    assert month("2020-05") not in release_vintages(t)
    assert str(release_of(t, month("2020-03"), 3)) == "2020-07"
    assert release_of(t, month("2020-06"), 3) is None
    out = realised(t, {month("2020-07"): month("2020-06")}, 1, "first")
    assert out["actual"].isna().all()          # no third release yet, so not scored at all


def test_only_one_month_holes_of_predictors_are_filled():
    x = pd.Series([1.0, np.nan, 4.0, np.nan, np.nan, 5.0, np.nan], index=pd.period_range("2025-09", periods=7, freq="M"))
    y, holes = fill_single_gap(x, positive=True)
    assert [str(h) for h in holes] == ["2025-10"] and y.iloc[1] == pytest.approx(2.0)
    assert y.isna().tolist() == [False, False, False, True, True, False, True]


def test_unscored_development_dates(data):
    """A date is unscored when its third release came out after December 2014."""
    assert {h: int(development_actuals(h)["actual"].isna().sum()) for h in HORIZONS} == {1: 3, 3: 5, 6: 8, 12: 14}
    used = development_actuals(3).dropna()["actual_vintage"]
    assert max(used) == "2014-12"


def test_survey_of_forecasters_respects_its_release_dates(data):
    from rtdata import spf
    from rtdata.sources import raw_path
    if not raw_path("spf_dates").exists():
        pytest.skip("raw files not present")
    # the survey of the first quarter of 1993 came out on 1 March, not in February
    assert str(spf.known_at("1993-02").name) == "1992Q4" and str(spf.known_at("1993-03").name) == "1993Q1"
    # the fourth-quarter survey of 2013 was delayed by the shutdown
    t = spf.release_dates()
    assert t.is_monotonic_increasing and len(t) == t.index[-1].ordinal - t.index[0].ordinal + 1
    with pytest.raises(PermissionError):
        spf.known_at("2015-02")


def test_training_window_never_collapses(data):
    """Rows for h = 3 with every feature: never below 180, and no loss except when
    the publisher shortened the production history (1997) or when seven series join (1998)."""
    n = pd.Series({v: len(data.snapshot(v).training_rows(3)) for v in data.forecast_dates()})
    assert n.iloc[0] == 180 and n.min() == 180
    assert [str(v) for v in n.index[n.diff() < 0]] == ["1997-02", "1997-12", "1998-11"]

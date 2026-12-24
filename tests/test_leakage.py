"""No number published after the forecast date may reach the features or training targets."""
import numpy as np
import pandas as pd
import pytest
from leak_tools import corrupt_after, same_features

from rtdata.build import financial_months
from rtdata.config import FIRST_FORECAST, FIRST_TEST, HORIZONS, month
from rtdata.vintages import TestPeriodLocked


def test_later_data_never_changes_a_snapshot(data):
    """All development forecast dates, including the 1995-96 and 2013 shutdowns."""
    rng = np.random.default_rng(0)
    dates = data.forecast_dates()
    assert len(dates) == 378
    for v in dates:
        before, after = data.snapshot(v), corrupt_after(data, v, rng).snapshot(v)
        assert same_features(before, after), v
        for h in HORIZONS:
            pd.testing.assert_series_equal(before.y(h), after.y(h))


def test_the_leakage_test_can_fail(data):
    """Positive control: changing the vintage in use must change the features, and a
    corrupted future must be visible one month later."""
    v = month("2005-06")
    s = data.snapshot(v)
    damaged = corrupt_after(data, v - 1, np.random.default_rng(0)).snapshot(v)
    assert not same_features(s, damaged)
    changed = [c for c in s.X if not s.X[c].equals(damaged.X[c])]
    assert set(s.X.columns) - set(changed) <= {"unemployment_change", "money_m2"}  # May vintage, still in use


def test_yields_use_only_days_published_by_month_end():
    days = pd.bdate_range("2003-01-01", "2003-04-30")
    daily = pd.DataFrame({"RIFLGFCY10_N.B": 4.0, "RIFLGFCY01_N.B": 1.0}, index=days)
    monthly = pd.DataFrame({"RIFSPFF_N.M": 1.0, "RIFLGFCY10_N.M": 4.0, "RIFSGFSM03_N.M": 1.0},
                           index=pd.period_range("2003-01", "2003-04", freq="M"))
    shocked = daily.copy()
    shocked.loc["2003-03-31":] = 99.0   # the 31 March value is published on 1 April
    a, b = (financial_months(d, monthly)["h15_same_month"] for d in (daily, shocked))
    assert a.loc["2003-03"].equals(b.loc["2003-03"])
    assert not a.loc["2003-04"].equals(b.loc["2003-04"])


def test_test_period_is_locked(data):
    from rtdata import locked
    with pytest.raises(TestPeriodLocked):
        data.snapshot(FIRST_TEST)
    with pytest.raises(TestPeriodLocked):
        locked.open_test_inputs()
    with pytest.raises(TestPeriodLocked):
        locked.open_test_actuals(3)
    with pytest.raises(TestPeriodLocked):
        locked.open_test_actuals(3, this_is_the_final_test=True)   # no reason given


def test_development_store_holds_no_test_vintage(data):
    for name, t in data.vintages.items():
        assert t.columns.max() < FIRST_TEST and t.index.max() < FIRST_TEST, name
    for name, t in data.single.items():
        assert t.index.max() < FIRST_TEST, name
    with pytest.raises(ValueError):
        data.snapshot(FIRST_FORECAST - 1)


def test_the_box_works_and_logs_without_opening_it(data, monkeypatch, tmp_path):
    """Runs the test-actuals function on DEVELOPMENT numbers relabelled 143 months later."""
    from rtdata import locked
    from rtdata.actuals import development_actuals
    from rtdata.config import LAST_VINTAGE
    from rtdata.vintages import RealTimeData
    shift = LAST_VINTAGE.ordinal - month("2014-12").ordinal
    ipt = data.vintages["ipt"].copy()
    ipt.index, ipt.columns = ipt.index + shift, ipt.columns + shift
    monkeypatch.setattr(locked, "open_test_inputs", lambda **k: RealTimeData({"ipt": ipt}, {}, LAST_VINTAGE))
    monkeypatch.setattr(locked, "LOG", tmp_path / "log.csv")
    out = locked.open_test_actuals(3, this_is_the_final_test=True, reason="unit test, fake data")
    dev = development_actuals(3)["actual"]
    dev.index = dev.index + shift
    pd.testing.assert_series_equal(out["actual"], dev.reindex(out.index), check_names=False)
    assert out.index[0] == FIRST_TEST and out["shutdown_2025"].sum() == 5
    assert "fake data" in (tmp_path / "log.csv").read_text()

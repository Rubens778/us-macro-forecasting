"""Models and scores. Real development data are used only to look for leaks, never to print a score."""
import warnings

import numpy as np
import pandas as pd
import pytest
from leak_tools import corrupt_after

from forecasting import backtest, models, scores
from rtdata.config import month

warnings.filterwarnings("ignore", message="X does not have valid feature names")


@pytest.fixture(scope="module")
def quick():
    """Small forests, for speed. The leak checks do not depend on the number of trees."""
    old = models.FOREST, models.BOOSTING, models.SEEDS
    models.FOREST, models.BOOSTING, models.SEEDS = {**old[0], "n_estimators": 5}, {**old[1], "n_estimators": 10}, (1,)
    yield
    models.FOREST, models.BOOSTING, models.SEEDS = old


@pytest.mark.parametrize("v, h", [("1983-07", 12), ("1996-01", 3), ("1998-11", 1), ("2009-02", 3), ("2014-12", 6)])
def test_later_numbers_never_change_a_forecast(data, quick, v, h):
    v = month(v)
    clean = models.forecast(data.snapshot(v), h)
    damaged = models.forecast(corrupt_after(data, v, np.random.default_rng(1)).snapshot(v), h)
    assert clean == damaged and set(clean) == set(models.MODELS)
    control = models.forecast(corrupt_after(data, v - 1, np.random.default_rng(1)).snapshot(v), h)
    assert control != clean                                      # the check can fail


def test_production_files_that_start_later(data, quick):
    """In 1997-98 the first rows have the predictors but not yet 12 growth rates."""
    parts = models.design(data.snapshot("1997-06"), 3)
    own, wide = parts["own"][3], parts["wide"][3]
    assert len(wide.difference(own)) > 0
    f = models.forecast(data.snapshot("1997-06"), 3)
    assert set(f) == set(models.MODELS) and np.isfinite(list(f.values())).all()


def test_blocks_leave_a_gap_of_h_rows():
    for n, h in ((180, 12), (487, 3), (101, 1)):
        checks = [c for _, c in models.blocks(n, h)]
        assert np.array_equal(np.concatenate(checks), np.arange(n))
        for fit, check in models.blocks(n, h):
            assert min(abs(fit[:, None] - check[None]).min(1)) == h + 1


def test_clip_uses_training_rows_only():
    train = np.arange(101.0)[:, None]
    a, b = models.clip(train, np.array([[1e6]]))
    assert np.array_equal(a, train) and b[0, 0] == 50 + models.CLIP * 50


def test_ridge_equals_the_textbook_formula():
    rng = np.random.default_rng(0)
    Z, y, new = rng.normal(size=(60, 5)), rng.normal(size=60), rng.normal(size=(4, 5))
    S, N = models.standardise(Z, new)
    for k in (0, 12, 24):
        b = np.linalg.solve(S.T @ S + models.RIDGE_GRID[k] * np.eye(5), S.T @ (y - y.mean()))
        assert models.ridge_path(Z, y, new)[k] == pytest.approx(y.mean() + N @ b)


def test_benchmark_equals_a_direct_regression(data):
    """AR by hand for one date, with numpy only."""
    s = data.snapshot("2005-06")
    own, y = s.X["ip_total"], s.y(3)
    best = (np.inf, None)
    lags = pd.concat([own.shift(k) for k in range(12)], axis=1)
    ok = lags.notna().all(axis=1) & y.notna()
    q1, q2, q3 = np.percentile(lags[ok], [25, 50, 75], axis=0)
    lags = lags.clip(q2 - 5 * (q3 - q1), q2 + 5 * (q3 - q1), axis=1)
    for p in range(1, 13):
        A = np.column_stack([np.ones(ok.sum()), lags[ok].iloc[:, :p]])
        b, *_ = np.linalg.lstsq(A, y[ok], rcond=None)
        n, sse = len(A), ((y[ok] - A @ b) ** 2).sum()
        best = min(best, (n * np.log(sse / n) + (p + 1) * np.log(n), b[0] + lags.iloc[-1, :p] @ b[1:]))
    parts = models.design(s, 3)["own"]
    assert models.best_by_bic((parts[0][:, :p], parts[1][:p], parts[2]) for p in range(1, 13)) == pytest.approx(best[1])


def test_combination_and_range(data, quick):
    s = data.snapshot("2009-02")
    f, y = models.forecast(s, 3), s.y(3).dropna()
    assert f["combination"] == pytest.approx(np.mean([f[k] for k in models.PARTS])) and f["zero"] == 0
    assert all(y.min() <= x <= y.max() for k, x in f.items() if k != "zero")


def test_diebold_mariano():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=80) ** 2, rng.normal(size=80) ** 2
    d, n = a - b, 80
    t = d.mean() / np.sqrt(d.var() / n) * np.sqrt((n - 1) / n)              # h = 1: no autocovariance
    assert scores.diebold_mariano(a, b, 1)["t"] == pytest.approx(t)
    assert scores.diebold_mariano(b, a, 3)["t"] == pytest.approx(-scores.diebold_mariano(a, b, 3)["t"])
    wrong = [scores.diebold_mariano(rng.normal(size=136) ** 2, rng.normal(size=136) ** 2, 3)["p"] < 0.05 for _ in range(2000)]
    assert 0.03 < np.mean(wrong) < 0.08                                       # equal models: about 5% false alarms


def test_diebold_mariano_uses_the_autocovariances():
    """Overlapping targets make neighbouring losses similar. h = 3, by hand."""
    e = np.convolve(np.random.default_rng(1).normal(size=62), np.ones(3), "valid") + 0.3
    n, x = len(e), e - e.mean()
    variance = (x @ x + 2 * x[1:] @ x[:-1] + 2 * x[2:] @ x[:-2]) / n
    got = scores.diebold_mariano(e, np.zeros(n), 3)
    assert got["weights"] == "equal" and got["t"] == pytest.approx(e.mean() / np.sqrt(variance / n) * np.sqrt((n - 5 + 6 / n) / n))


def test_table_on_invented_forecasts():
    dates = pd.period_range("2000-01", periods=6, freq="M")
    actual = pd.Series([1.0, -1, 2, 3, np.nan, 1], dates)
    f = pd.DataFrame({(1, "ar"): 0.5, (1, "zero"): 0.0, (1, "ridge"): actual.fillna(9)}, index=dates)
    f.columns = pd.MultiIndex.from_tuples(f.columns)
    t = scores.table(f, actual, 1)
    assert t.loc["ridge", "rmse"] == 0 and t.loc["ar", "rmse_ratio"] == 1 and t.loc["ar", "n"] == 5
    assert t.loc["zero", "rmse"] == pytest.approx(np.sqrt(16 / 5)) and t.loc["ar", "direction_right"] == 0.8
    with pytest.raises(ValueError, match="missing"):
        scores.table(f.drop(dates[0]), actual, 1)


def test_touching_a_period():
    dates = pd.period_range("2019-11", "2021-09", freq="M")
    T = pd.Series(dates - 1, dates)
    hit = scores.touches(dates, T, 3, "2020-03", "2021-06")
    assert hit.idxmax() == pd.Period("2020-01", "M") and hit[hit].index[-1] == pd.Period("2021-06", "M")


def test_cache_is_tied_to_code_and_data(monkeypatch, data):
    before = backtest.key("development")
    assert before != backtest.key("test") and before == backtest.key("development")
    monkeypatch.setattr(backtest, "fingerprint", lambda: {"src/forecasting/models.py": "changed"})
    assert backtest.key("development") != before


def test_hindsight_changes_values_but_not_dates(data):
    from forecasting.hindsight import Hindsight
    late = Hindsight(data.vintages, data.single, data.last)
    for v in ("1983-07", "1997-06", "2005-06", "2014-12"):
        a, b = data.snapshot(v), late.snapshot(v)
        assert a.T == b.T and a.last_month == b.last_month and list(a.X) == list(b.X) and a.X.index.equals(b.X.index)
        assert np.isfinite(b.X.iloc[-1]).all()
        same = a.v == max(data.vintages["ipt"].columns)
        assert same or not np.allclose(a.X["ip_total"], b.X["ip_total"], equal_nan=True)

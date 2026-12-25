"""Every result on the front page comes from a saved file."""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from forecasting import scores
from forecasting.models import CANDIDATES

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
README = (ROOT / "README.md").read_text(encoding="utf-8")
ROWS = pd.read_csv(RESULTS / "breakdown.csv").set_index(["period", "release", "horizon", "group", "model"]).sort_index()
NO_COVID = "without 2020-03 to 2021-06"


def ratio(period, h, model, group="all"):
    return ROWS.loc[(period, "third", h, group, model), "rmse_ratio"]


@pytest.mark.parametrize("name, model", [("Zero growth", "zero"), ("Average growth so far", "mean"), ("Factor model", "factor"),
                                         ("Ridge regression", "ridge"), ("Elastic net", "enet"), ("Random forest", "forest"),
                                         ("LightGBM", "boosting"), ("**Combination** (average of all except zero growth)", "combination")])
def test_main_table(name, model):
    assert f"| {name} | {ratio('development', 3, model):.3f} | **{ratio('test', 3, model):.3f}** | {ratio('test', 3, model, NO_COVID):.3f} |" in README


def test_horizon_table():
    for h in (1, 3, 6, 12):
        x = ROWS.loc[("test", "third", h, "all", "combination")]
        name, p = ("**3 (headline)**", f"**{x.dm_p:.2f}**") if h == 3 else (h, f"{x.dm_p:.2f}")
        assert f"| {name} | {ratio('development', h, 'combination'):.3f} | {x.rmse_ratio:.3f} | {p} | {ratio('test', h, 'combination', NO_COVID):.3f} |" in README


def test_sentences():
    x = ROWS.loc[("test", "third", 3, "all", "combination")]
    assert f"{100 * (1 - x.rmse_ratio):.1f}% lower error" in README and f"(p = {x.dm_p:.2f})" in README
    n = [int(ROWS.loc[(p, "third", 3, g, "ar"), "n"]) for p, g in (("development", "all"), ("test", "all"), ("test", NO_COVID))]
    assert "{} forecasts in development, {} in the test, {} in the last column".format(*n) in README
    assert f"right sign in {x.direction_right:.0%} of the test months, \"always up\" in {x.always_up_right:.0%}" in README
    a, b = (ROWS.loc[("test", "third", 3, g, "ar")] for g in ("only 2020-03 to 2021-06", NO_COVID))
    assert f"For the {int(a.n)} forecasts that touch" in README and f"is {a.rmse:.1f} points. For the others it is {b.rmse:.1f}" in README
    assert f"zero growth was {ratio('development', 3, 'zero') - 1:.0%} worse" in README


def test_price_of_hindsight():
    h = pd.read_csv(RESULTS / "hindsight_scores.csv").set_index(["period", "release", "horizon", "group", "model"])
    for name, period, group in (("Development, 1983 to 2014", "development", "all"), ("Test", "test", "all"),
                                ("Test without March 2020 to June 2021", "test", NO_COVID)):
        a, c = (h.loc[(period, "latest", 3, group, m)] for m in ("ar", "combination"))
        assert (f"| {name} | {-a.change_percent:.1f}% | {-c.change_percent:.1f}% | {c.rmse_real_time / a.rmse_real_time:.3f} | "
                f"{c.rmse_hindsight / a.rmse_hindsight:.3f} |") in README


def test_other_views():
    x = lambda release, group: ROWS.loc[("test", release, 3, group, "combination"), "rmse_ratio"]  # noqa: E731
    assert f"the combination has {x('latest', 'all'):.3f} in the test" in README
    assert f"shutdown it has {x('third', 'without the 2025 shutdown months'):.3f}" in README
    one = ROWS.loc[(slice(None), "third", 1, "all", "combination"), "dm_p"]
    assert one.loc["development"].iloc[0] < 0.001 and f"not in the test (p = {one.loc['test'].iloc[0]:.2f})" in README
    a, b = (ROWS.loc[("test", "third", 3, g, "ar"), "n"] for g in ("all", "target month not in a recession"))
    assert a - b == 2


def test_zero_growth_gains_from_the_pandemic():
    rows = {g: ROWS.loc[("test", "third", 3, g)] for g in ("all", "only 2020-03 to 2021-06")}
    gain = {g: r.loc["ar", "n"] * (r.loc["ar", "rmse"] ** 2 - r.loc["zero", "rmse"] ** 2) for g, r in rows.items()}
    assert f"{gain['only 2020-03 to 2021-06'] / gain['all']:.0%} of its gain in the test comes from the 18 forecasts" in README


def test_frozen_code_is_unchanged():
    from forecasting import backtest
    for path, checksum in json.loads((RESULTS / "frozen.json").read_text())["sha256"].items():
        if (ROOT / path).exists():
            assert backtest.file_hash(ROOT / path) == checksum, path


def test_six_months():
    f = scores.read_forecasts(RESULTS / "test_forecasts.csv")[3]
    y = pd.read_csv(RESULTS / "test_actuals_third_h3.csv", index_col=0)["actual"]
    y.index = pd.PeriodIndex(y.index, freq="M")
    gain = ((f["ar"] - y) ** 2 - (f["combination"] - y) ** 2).dropna()
    top = gain[gain.abs().sort_values(ascending=False).index[:6]].sum() / gain.sum()
    assert f"one of them a loss, make up {top:.0%} of the total gain" in README and len(gain) == 136
    assert (gain[gain.abs().sort_values(ascending=False).index[:6]] < 0).sum() == 1


def test_scores_follow_from_the_saved_forecasts():
    for period in ("development", "test"):
        f, saved = scores.read_forecasts(RESULTS / f"{period}_forecasts.csv"), pd.read_csv(RESULTS / f"{period}_scores.csv")
        for release in ("third", "latest"):
            for h in (1, 3, 6, 12):
                y = pd.read_csv(RESULTS / f"{period}_actuals_{release}_h{h}.csv", index_col=0)["actual"]
                y.index = pd.PeriodIndex(y.index, freq="M")
                new = scores.table(f, y, h)
                old = saved[(saved.release == release) & (saved.horizon == h)].set_index("model")
                assert np.allclose(new["rmse"], old["rmse"].reindex(new.index), atol=2e-5)
                assert np.allclose(new["dm_p"], old["dm_p"].reindex(new.index), atol=1e-4, equal_nan=True)


def test_headline_was_frozen_before_the_test():
    frozen, started = (json.loads((RESULTS / f"{n}.json").read_text()) for n in ("frozen", "test_started"))
    dev = ROWS.loc[("development", "third", 3, "all")]
    assert frozen["headline_model"] == started["headline_model"] == dev.loc[list(CANDIDATES), "rmse"].idxmin() == "combination"
    assert frozen["created"] < started["started"]


def test_version_1_numbers():
    d = pd.DataFrame(json.loads((ROOT / "data" / "description" / "v1_leak.json").read_text())["results"])
    clean = d[d.forecast.str.contains("inside each fold")]
    constant = d[d.forecast.str.startswith("constant")].mean_fold_rmse.iloc[0]
    assert f"right direction in {clean.direction_right.mean():.0%} of the months" in README
    assert f"({constant:.3f} against {clean.mean_fold_rmse.mean():.3f})" in README


def test_links():
    for x in re.findall(r"\]\(([^)#]+)\)", README) + re.findall(r'src="([^"]+)"', README):
        assert x.startswith("http") or (ROOT / x).exists(), x

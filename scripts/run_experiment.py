"""The experiment of EXPERIMENT_PLAN.md, step by step.

    python scripts/run_experiment.py develop --workers 3     forecasts for 1983-07 to 2014-12, scores on the development dates
    python scripts/run_experiment.py freeze                  headline model by the rule of the plan, checksums of code and data
    python scripts/run_experiment.py test --workers 3        the one test: 2015-01 to 2026-11. Refuses to run twice

An interrupted run continues with the dates that are missing.
"""
import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from forecasting import backtest, models, scores  # noqa: E402
from rtdata.actuals import development_actuals  # noqa: E402
from rtdata.config import FIRST_TEST, HEADLINE_HORIZON, HORIZONS  # noqa: E402
from rtdata.vintages import RealTimeData  # noqa: E402

RESULTS = ROOT / "results"
FROZEN, STARTED = RESULTS / "frozen.json", RESULTS / "test_started.json"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(path, content):
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8", newline="\n")


def all_scores(forecasts, actuals):
    """actuals: {release: {horizon: Series}}. One long table."""
    parts = []
    for release, by_h in actuals.items():
        for h, y in by_h.items():
            parts.append(scores.table(forecasts, y, h).rename_axis("model").reset_index().assign(release=release, horizon=h))
    t = pd.concat(parts)
    first = ["release", "horizon", "model"]
    return t[first + [c for c in t if c not in first]].round(6)


def need(folder):
    if not (ROOT / "data" / "built" / folder / "ipt.parquet").exists():
        sys.exit("The data are missing. Run first: python scripts/build_dataset.py")


def develop(args):
    need("development")
    dates = [str(v) for v in RealTimeData().forecast_dates()]
    result = backtest.run("development", RealTimeData, dates, args.workers)
    backtest.write_forecasts(RESULTS / "development_forecasts.csv", result)
    f = scores.read_forecasts(RESULTS / "development_forecasts.csv")
    actuals = {r: {h: development_actuals(h, r)["actual"] for h in HORIZONS} for r in ("third", "latest")}
    t = all_scores(f, actuals)
    t.to_csv(RESULTS / "development_scores.csv", index=False, lineterminator="\n")
    print(t[t.release == "third"].pivot(index="model", columns="horizon", values="rmse_ratio").loc[list(models.MODELS)].round(3))


def headline(t):
    """Rule 1 of the section "Choice and test"."""
    t = t[(t.release == "third") & (t.horizon == HEADLINE_HORIZON) & t.model.isin(models.CANDIDATES)]
    return t.loc[t.rmse.idxmin(), "model"]


def freeze(args):
    if STARTED.exists():
        sys.exit("The test has been run. The frozen choice can no longer change.")
    t = pd.read_csv(RESULTS / "development_scores.csv")
    settings = {k: getattr(models, k) for k in ("LAGS", "MAX_AR", "MAX_AR_FACTOR", "MAX_FACTORS", "BLOCKS", "CLIP", "SEEDS",
                                               "ENET_RATIO", "ENET_STEPS", "FOREST", "BOOSTING", "PARTS")}
    save(FROZEN, {"created": now(), "headline_model": headline(t), "headline_horizon": HEADLINE_HORIZON, "benchmark": scores.BENCHMARK,
                  "settings": settings, "ridge_grid": [float(x) for x in models.RIDGE_GRID],
                  "sha256": backtest.fingerprint() | {p: backtest.file_hash(ROOT / p) for p in (
                      "src/forecasting/scores.py", "src/rtdata/locked.py", "results/development_forecasts.csv",
                      "results/development_scores.csv")}})
    print(f"Headline model: {headline(t)}. Commit results/frozen.json before the test.")


def open_test():
    from rtdata.locked import open_test_inputs
    return open_test_inputs(this_is_the_final_test=True)


def test(args):
    need("test_locked")
    from rtdata.locked import SHUTDOWN_2025, open_test_actuals  # noqa: F401
    if not FROZEN.exists():
        sys.exit("Run freeze first.")
    frozen = json.loads(FROZEN.read_text())
    changed = [p for p, h in frozen["sha256"].items() if backtest.file_hash(ROOT / p) != h]
    if changed:
        sys.exit(f"Changed since the freeze: {', '.join(changed)}")
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    if git("status", "--porcelain", "--", "results/frozen.json", "src") or not git("log", "-1", "--format=%h", "--", "results/frozen.json"):
        sys.exit("Commit results/frozen.json and src/ first.")
    if (RESULTS / "test_scores.csv").exists():
        sys.exit("The test has already been run.")
    if not STARTED.exists():                               # an interrupted run may continue: the frozen code is the same
        save(STARTED, {"started": now(), "commit": git("rev-parse", "HEAD"), "headline_model": frozen["headline_model"]})
    dates = [str(v) for v in open_test().forecast_dates(FIRST_TEST)]
    result = backtest.run("test", open_test, dates, args.workers)
    backtest.write_forecasts(RESULTS / "test_forecasts.csv", result)
    f = scores.read_forecasts(RESULTS / "test_forecasts.csv")
    actuals = {}
    for r in ("third", "latest"):
        actuals[r] = {}
        for h in HORIZONS:
            a = open_test_actuals(h, r, this_is_the_final_test=True, reason="final test of the frozen models")
            a.round(6).to_csv(RESULTS / f"test_actuals_{r}_h{h}.csv", lineterminator="\n")
            actuals[r][h] = a["actual"]
    all_scores(f, actuals).to_csv(RESULTS / "test_scores.csv", index=False, lineterminator="\n")
    print("Done: results/test_scores.csv")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=["develop", "freeze", "test"])
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    {"develop": develop, "freeze": freeze, "test": test}[a.step](a)

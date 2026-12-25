"""The price of hindsight (section "Fixed in advance as descriptions" of EXPERIMENT_PLAN.md). Only after the test.

    python scripts/run_hindsight.py --workers 3
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from forecasting import backtest  # noqa: E402
from forecasting.hindsight import open_hindsight  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    if not (ROOT / "results" / "test_scores.csv").exists():
        sys.exit("Run the test first.")
    dates = [str(v) for v in open_hindsight().forecast_dates()]
    backtest.write_forecasts(ROOT / "results" / "hindsight_forecasts.csv", backtest.run("hindsight", open_hindsight, dates, a.workers))
    print("Done: results/hindsight_forecasts.csv")

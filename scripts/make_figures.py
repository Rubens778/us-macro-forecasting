"""Figures of the README, from saved results.

    python scripts/make_figures.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from analyse import RESULTS, actuals, recession_months  # noqa: E402
from forecasting.models import MODELS  # noqa: E402
from forecasting.scores import read_forecasts  # noqa: E402
from rtdata.config import HEADLINE_HORIZON as H  # noqa: E402

BLUE, ORANGE, AQUA, INK, SOFT, GRID = "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e4e4e4"
OUT = RESULTS / "figures"
NAMES = {"zero": "Zero growth", "mean": "Average growth", "factor": "Factor model", "ridge": "Ridge", "enet": "Elastic net",
         "forest": "Random forest", "boosting": "LightGBM", "combination": "Combination (headline)"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": INK,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 11, "axes.titlelocation": "left"})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white", metadata={"Software": None})
    plt.close(fig)
    print(name)


def ratios():
    t = pd.read_csv(RESULTS / "breakdown.csv")
    t = t[(t.release == "third") & (t.horizon == H)].set_index(["period", "group", "model"]).rmse_ratio
    rows = [m for m in MODELS if m != "ar"][::-1]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.axvline(1, color=INK, lw=1)
    for shift, (key, colour, label) in zip((0.22, 0, -0.22), ((("development", "all"), BLUE, "Development, 1983 to 2014"), (("test", "all"), ORANGE, "Test, 2015 to 2026"),
                               (("test", "without 2020-03 to 2021-06"), AQUA, "Test without March 2020 to June 2021"))):
        ax.scatter([t[(*key, m)] for m in rows], [i + shift for i in range(len(rows))], s=52, color=colour, edgecolor="white", lw=1, label=label, zorder=3)
    ax.set_yticks(range(len(rows)), [NAMES[m] for m in rows])
    ax.grid(axis="x", color=GRID)
    ax.tick_params(length=0)
    ax.set_xlabel("Error (RMSE) relative to the autoregression. Left of 1.0 is better")
    ax.set_title(f"Growth over the next {H} months", pad=34)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False, fontsize=8.5, handletextpad=0.1, columnspacing=1)
    save(fig, "error_by_model.png")


def shade(ax, first, last):
    for m in recession_months():
        if first <= m <= last:
            ax.axvspan(m.start_time, (m + 1).start_time, color="#ececec", lw=0, zorder=0)


def running_gain():
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), width_ratios=[2, 1.2])
    for ax, period, title in zip(axes, ("development", "test"), ("Development", "Test")):
        y = actuals(period, "third", H)["actual"].dropna()
        f = read_forecasts(RESULTS / f"{period}_forecasts.csv")[H].reindex(y.index)
        gain = ((f["ar"] - y) ** 2 - (f["combination"] - y) ** 2).cumsum()
        shade(ax, y.index[0], y.index[-1])
        ax.axhline(0, color=INK, lw=1)
        ax.plot(gain.index.to_timestamp(), gain, color=BLUE, lw=2)
        ax.grid(axis="y", color=GRID)
        ax.tick_params(length=0)
        ax.set_title(title)
    axes[0].set_ylabel("Running sum of squared error,\nautoregression minus combination")
    fig.supxlabel("Forecast date. The line rises when the combination is better. Grey: recessions (NBER). The two vertical scales differ.", fontsize=8.5, color=SOFT)
    fig.tight_layout()
    save(fig, "running_gain.png")


def test_forecasts():
    y = actuals("test", "third", H)["actual"].dropna()
    f = read_forecasts(RESULTS / "test_forecasts.csv")[H].reindex(y.index)
    x = y.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(9.5, 3.6))
    shade(ax, y.index[0], y.index[-1])
    ax.axhline(0, color=GRID, lw=1)
    ax.plot(x, y, color=SOFT, lw=1.6, label="What happened (third release)")
    ax.plot(x, f["ar"], color=ORANGE, lw=1.8, label="Autoregression")
    ax.plot(x, f["combination"], color=BLUE, lw=1.8, label="Combination")
    ax.grid(axis="y", color=GRID)
    ax.tick_params(length=0)
    ax.set_ylabel("Growth over 3 months,\nannualised points")
    ax.set_xlabel("Forecast date")
    ax.set_title("Forecasts in the test period", pad=22)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False, fontsize=8.5)
    save(fig, "test_forecasts.png")


if __name__ == "__main__":
    ratios()
    running_gain()
    test_forecasts()

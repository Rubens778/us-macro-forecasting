"""Scores of saved forecasts. Nothing here fits a model."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

BENCHMARK = "ar"


def read_forecasts(path) -> pd.DataFrame:
    """Rows: forecast dates. Columns: (horizon, model)."""
    f = pd.read_csv(path)
    f["forecast_date"] = pd.PeriodIndex(f["forecast_date"], freq="M")
    return f.pivot(index="forecast_date", columns=["horizon", "model"], values="forecast")


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, h: int) -> dict:
    """Is the mean of loss_a - loss_b different from 0? Variance with h - 1 autocovariances, small-sample correction and
    t distribution of Harvey, Leybourne and Newbold (1997). If that variance is not positive, Bartlett weights are used."""
    d = np.asarray(loss_a, float) - np.asarray(loss_b, float)
    n, e = len(d), d - d.mean()
    cov = [e[k:] @ e[: n - k] / n for k in range(h)]
    variance, weights = cov[0] + 2 * sum(cov[1:]), "equal"
    if variance <= 0:
        variance, weights = cov[0] + 2 * sum((1 - k / h) * c for k, c in enumerate(cov) if k), "Bartlett"
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    t = correction * d.mean() / np.sqrt(variance / n)
    return {"n": n, "mean_difference": float(d.mean()), "t": float(t), "p": float(2 * stats.t.sf(abs(t), n - 1)), "weights": weights}


def table(forecasts: pd.DataFrame, actual: pd.Series, h: int, keep: pd.Series | None = None) -> pd.DataFrame:
    """One row per model, on the dates that have an actual value (and, if given, where keep is True)."""
    y = actual.dropna()
    if keep is not None:
        y = y[keep.reindex(y.index)]
    f = forecasts[h].reindex(y.index)
    if f.isna().any().any():
        raise ValueError("a forecast is missing on a scored date")
    error = f.sub(y, axis=0)
    rmse = np.sqrt((error ** 2).mean())
    out = pd.DataFrame({"n": len(y), "rmse": rmse, "rmse_ratio": rmse / rmse[BENCHMARK], "mae": error.abs().mean(),
                        "mae_ratio": error.abs().mean() / error[BENCHMARK].abs().mean(), "bias": error.mean(),
                        "direction_right": (np.sign(f).eq(np.sign(y), axis=0)).mean()})
    out.loc["zero", "direction_right"] = np.nan          # a forecast of zero has no direction
    test = {m: diebold_mariano(error[m] ** 2, error[BENCHMARK] ** 2, h) for m in f.columns if m != BENCHMARK}
    out["dm_t"], out["dm_p"] = pd.Series({m: d["t"] for m, d in test.items()}), pd.Series({m: d["p"] for m, d in test.items()})
    out["always_up_right"] = float((y > 0).mean())
    return out


def target_window(dates: pd.PeriodIndex, T: pd.Series, h: int) -> tuple[pd.Series, pd.Series]:
    """First and last month whose growth is part of the target: T + 1 and T + h."""
    return T.reindex(dates) + 1, T.reindex(dates) + h


def touches(dates, T, h, first, last) -> pd.Series:
    start, end = target_window(dates, T, h)
    return (start <= pd.Period(last, "M")) & (end >= pd.Period(first, "M"))

"""All models of the plan. Every function sees one snapshot only, so nothing after the forecast date can enter.

forecast(snapshot, h) returns one number per model, in annualised percentage points.
"""
from __future__ import annotations

import warnings

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import enet_path

from rtdata.vintages import add_lags

LAGS = 2                             # lags of every predictor for ridge, enet, forest and boosting
MAX_AR, MAX_AR_FACTOR, MAX_FACTORS = 12, 6, 4
BLOCKS = 5
CLIP = 5.0                           # interquartile ranges around the training median
SEEDS = (1, 2, 3)
RIDGE_GRID = np.logspace(-1, 5, 25)  # penalty for standardised predictors, sum of squared errors
ENET_RATIO, ENET_STEPS = 0.5, 40
FOREST = dict(n_estimators=100, max_features=1 / 3, min_samples_leaf=5, n_jobs=1)
BOOSTING = dict(n_estimators=200, learning_rate=0.03, num_leaves=7, min_child_samples=20, subsample=0.7,
                subsample_freq=1, colsample_bytree=0.5, n_jobs=1, verbose=-1, deterministic=True, force_row_wise=True)
PARTS = ("mean", "ar", "factor", "ridge", "enet", "forest", "boosting")          # of the combination
MODELS = ("zero", *PARTS, "combination")
CANDIDATES = ("factor", "ridge", "enet", "forest", "boosting", "combination")    # for the headline


def clip(train: np.ndarray, new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rule 1 of the plan: median +- CLIP x interquartile range, both from the training rows."""
    q1, middle, q3 = np.percentile(train, [25, 50, 75], axis=0)
    low, high = middle - CLIP * (q3 - q1), middle + CLIP * (q3 - q1)
    return np.clip(train, low, high), np.clip(new, low, high)


def standardise(train: np.ndarray, new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centre, scale = train.mean(0), train.std(0)
    scale = np.where(scale > 0, scale, 1)
    return (train - centre) / scale, (new - centre) / scale


def blocks(n: int, h: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """(fit rows, check rows): contiguous blocks; the h rows on each side of a block are left out of the fit."""
    rows, out = np.arange(n), []
    for check in np.array_split(rows, BLOCKS):
        out.append((rows[(rows < check[0] - h) | (rows > check[-1] + h)], check))
    return out


def least_squares(Z: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Coefficients and BIC of a regression with a constant."""
    A = np.column_stack([np.ones(len(y)), Z])
    b = np.linalg.lstsq(A, y, rcond=None)[0]
    error = np.mean((y - A @ b) ** 2)
    return b, len(y) * np.log(error) + A.shape[1] * np.log(len(y))


def best_by_bic(options) -> float:
    """options: iterable of (training predictors, forecast row, target). Forecast of the one with the lowest BIC."""
    best = (np.inf, np.nan)
    for Z, z, y in options:
        b, bic = least_squares(Z, y)
        if bic < best[0]:
            best = (bic, float(b[0] + z @ b[1:]))
    return best[1]


def ridge_path(Z: np.ndarray, y: np.ndarray, Z_new: np.ndarray) -> np.ndarray:
    """Forecasts (penalties, new rows). Z is standardised inside; the constant is not penalised."""
    Z, Z_new = standardise(Z, Z_new)
    U, s, Vt = np.linalg.svd(Z, full_matrices=False)
    weights = s / (s ** 2 + RIDGE_GRID[:, None]) * (U.T @ (y - y.mean()))
    return y.mean() + weights @ (Z_new @ Vt.T).T


def enet_forecasts(Z: np.ndarray, y: np.ndarray, Z_new: np.ndarray, grid: np.ndarray) -> np.ndarray:
    Z, Z_new = standardise(Z, Z_new)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                  # the weakest penalties may stop before full convergence
        _, coefs, _ = enet_path(Z, y - y.mean(), l1_ratio=ENET_RATIO, alphas=grid, max_iter=2000, tol=1e-3)
    return y.mean() + coefs.T @ Z_new.T


def penalised(path, Z, y, z, h, grid=None) -> float:
    """Penalty by blocked cross-validation, then the forecast from all rows."""
    extra = () if grid is None else (grid,)
    loss = 0.0
    for fit, check in blocks(len(y), h):
        loss = loss + ((path(Z[fit], y[fit], Z[check], *extra) - y[check]) ** 2).sum(1)
    return float(path(Z, y, z[None], *extra)[int(np.argmin(loss)), 0])


def design(snapshot, h: int) -> dict:
    """Training rows and the forecast row, clipped. `ar`, `mean` and `factor` use the table "own"
    (factor: only its rows that are also in "wide"), the others the table "wide"."""
    y = snapshot.y(h)
    own = add_lags(snapshot.X[["ip_total"]], MAX_AR - 1)
    wide = add_lags(snapshot.X, LAGS)
    out = {}
    for name, table in (("own", own), ("wide", wide)):
        ok = table.notna().all(axis=1) & y.notna()
        new = table.iloc[[-1]].to_numpy(float)
        if not np.isfinite(new).all():
            raise ValueError(f"missing predictor at {snapshot.v}")
        Z, z = clip(table[ok].to_numpy(float), new)
        out[name] = (Z, z[0], y[ok].to_numpy(float), table.index[ok])
    return out


def forecast(snapshot, h: int) -> dict[str, float]:
    parts = design(snapshot, h)
    Z_own, z_own, y_own, own_rows = parts["own"]
    Z, z, y, rows = parts["wide"]
    out = {"mean": float(y_own.mean())}
    out["ar"] = best_by_bic((Z_own[:, :p], z_own[:p], y_own) for p in range(1, MAX_AR + 1))

    n = snapshot.X.shape[1]                                # the first n columns are the predictors without lags
    P, p_new = standardise(Z[:, :n], z[None, :n])
    _, _, Vt = np.linalg.svd(P, full_matrices=False)
    F, f_new = P @ Vt[:MAX_FACTORS].T, (p_new @ Vt[:MAX_FACTORS].T)[0]
    # Vintages of 1997-98 start later, so the first rows have too few growth rates. The factor model uses the rows of both tables.
    in_wide, in_own = own_rows.isin(rows), rows.isin(own_rows)
    own, F, y_both = Z_own[in_wide], F[in_own], y[in_own]
    assert len(own) == len(F) > 0 and np.array_equal(y_own[in_wide], y_both)
    out["factor"] = best_by_bic((np.column_stack([own[:, :p], F[:, :k]]), np.r_[z_own[:p], f_new[:k]], y_both)
                                for p in range(1, MAX_AR_FACTOR + 1) for k in range(1, MAX_FACTORS + 1))

    out["ridge"] = penalised(ridge_path, Z, y, z, h)
    top = np.abs(standardise(Z, Z)[0].T @ (y - y.mean())).max() / len(y) / ENET_RATIO
    out["enet"] = penalised(enet_forecasts, Z, y, z, h, grid=np.logspace(np.log10(top), np.log10(top) - 2.5, ENET_STEPS))
    out["forest"] = float(np.mean([RandomForestRegressor(random_state=s, **FOREST).fit(Z, y).predict(z[None])[0] for s in SEEDS]))
    out["boosting"] = float(np.mean([LGBMRegressor(random_state=s, **BOOSTING).fit(Z, y).predict(z[None])[0] for s in SEEDS]))

    low, high = y_own.min(), y_own.max()                   # rule 2 of the plan
    out = {k: float(np.clip(v, low, high)) for k, v in out.items()}
    out["combination"] = float(np.mean([out[k] for k in PARTS]))
    return {"zero": 0.0, **out}

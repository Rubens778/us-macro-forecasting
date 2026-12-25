"""Reproduce the feature selection leak of version 1 from its local data files.

Version 1 chose its 40 features with a forest fitted on ALL months, including the
months it was later evaluated on. This script repeats its backtest (17 expanding
folds, same tuned forest) twice: once with that list, and once with the selection
redone on the training rows of each fold. Version 1 used seed 42; the clean variant
depends on the seed, so several are run.

    python scripts/reproduce_v1_leak.py               seed 42 only, about 5 minutes
    python scripts/reproduce_v1_leak.py 42 0 1 2 3    five seeds, also saves the table

The version 1 files came from FRED and are no longer part of the repository. The
script looks for them in data/local_v1/processed and stops politely if they are absent.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "local_v1" / "processed" / "model_dataset_monthly.csv"
FEATURES = ROOT / "data" / "description" / "v1" / "selected_features.txt"
CONFIG = ROOT / "data" / "description" / "v1" / "best_tree_configs.json"
OUT = ROOT / "data" / "description" / "v1_leak.json"
TOP_N, FIRST_TRAIN, FOLD, STEP = 40, 180, 24, 12


def forest_forecast(x_train, y_train, x_test, params, seed):
    imputer = SimpleImputer(strategy="median").fit(x_train)
    model = RandomForestRegressor(random_state=seed, n_jobs=1, **params)
    return model.fit(imputer.transform(x_train), y_train).predict(imputer.transform(x_test))


def select(x, y, seed):
    """The selection step of version 1 (src/feature_selection.py in the tag pre-upgrade), on the rows it is given."""
    values = SimpleImputer(strategy="median").fit_transform(x)
    model = RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_split=5,
                                  min_samples_leaf=5, random_state=seed, n_jobs=1)
    importance = pd.Series(model.fit(values, y).feature_importances_, index=x.columns)
    return importance.sort_values(ascending=False).head(TOP_N).index.tolist()


def main() -> int:
    if not DATA.exists():
        print(f"Version 1 data not found at {DATA}. Nothing to reproduce.")
        return 0
    d = pd.read_csv(DATA, parse_dates=["date"]).sort_values("date", ignore_index=True)
    y = d["target"].to_numpy()
    x = d.drop(columns=["date", "target"]).replace([np.inf, -np.inf], np.nan)
    published = FEATURES.read_text().split()
    params = json.loads(CONFIG.read_text())["RandomForest_Tuned"]

    seeds = [int(a) for a in sys.argv[1:]] or [42]
    rows, end = [], FIRST_TRAIN
    while end + FOLD <= len(d):
        train, test = slice(0, end), slice(end, end + FOLD)
        x_train, x_test, y_train, y_test = x.iloc[train], x.iloc[test], y[train], y[test]

        def score(name, seed, forecast):
            rows.append((name, seed, np.sqrt(np.mean((y_test - forecast) ** 2)),
                         np.mean(np.sign(forecast) == np.sign(y_test))))

        for seed in seeds:
            score("forest, features chosen on all rows (version 1)", seed,
                  forest_forecast(x_train[published], y_train, x_test[published], params, seed))
            inside = select(x_train, y_train, seed)
            score("forest, features chosen inside each fold", seed,
                  forest_forecast(x_train[inside], y_train, x_test[inside], params, seed))
        score("constant: mean of the training months", "-", np.full(FOLD, y_train.mean()))
        rows.append(("always up", "-", np.nan, np.mean(y_test > 0)))
        end += STEP
    r = pd.DataFrame(rows, columns=["forecast", "seed", "mean_fold_rmse", "direction_right"])
    folds = int((r["forecast"] == "always up").sum())
    table = r.groupby(["forecast", "seed"], sort=False).mean().round(4)
    print(f"{folds} folds")
    print(table.to_string())
    if len(seeds) > 1:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        records = json.loads(table.reset_index().to_json(orient="records"))
        OUT.write_text(json.dumps({"folds": folds, "results": records}, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

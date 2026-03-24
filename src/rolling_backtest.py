from pathlib import Path
import warnings
import json

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 200)
pd.set_option("display.width", None)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "model_dataset_selected.csv"
CONFIG_PATH = PROJECT_ROOT / "models" / "best_tree_configs.json"

TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

FOLD_RESULTS_PATH = TABLES_DIR / "rolling_backtest_fold_results.csv"
SUMMARY_RESULTS_PATH = TABLES_DIR / "rolling_backtest_summary.csv"


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float((np.sign(y_true) == np.sign(y_pred)).mean())


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    da = directional_accuracy(y_true, y_pred)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "Directional_Accuracy": da
    }


def prepare_features(df: pd.DataFrame):
    X = df.drop(columns=["date", "target"], errors="ignore").copy()
    y = df["target"].copy()

    X = X.select_dtypes(include=["number"]).copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y


def expanding_window_splits(
    n_samples: int,
    initial_train_size: int = 180,
    val_size: int = 24,
    step_size: int = 12
):
    """
    Generate expanding-window folds.

    Example:
    - train: [0 : 180], val: [180 : 204]
    - train: [0 : 192], val: [192 : 216]
    - train: [0 : 204], val: [204 : 228]
    ...
    """
    folds = []
    train_end = initial_train_size

    while train_end + val_size <= n_samples:
        val_end = train_end + val_size
        folds.append((0, train_end, train_end, val_end))
        train_end += step_size

    return folds


def run_single_fold(model, train_df: pd.DataFrame, val_df: pd.DataFrame):
    X_train, y_train = prepare_features(train_df)
    X_val, y_val = prepare_features(val_df)

    imputer = SimpleImputer(strategy="median")

    X_train_imp = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index
    )
    X_val_imp = pd.DataFrame(
        imputer.transform(X_val),
        columns=X_val.columns,
        index=X_val.index
    )

    model.fit(X_train_imp, y_train)
    val_pred = model.predict(X_val_imp)

    metrics = evaluate_regression(y_val.values, val_pred)
    return metrics


def build_models(configs: dict):
    rf_params = configs["RandomForest_Tuned"]
    gb_params = configs["GradientBoosting_Tuned"]

    rf_model = RandomForestRegressor(
        random_state=42,
        n_jobs=-1,
        **rf_params
    )

    gb_model = GradientBoostingRegressor(
        random_state=42,
        **gb_params
    )

    return {
        "RandomForest_Tuned": rf_model,
        "GradientBoosting_Tuned": gb_model
    }


def main():
    print("=" * 100)
    print("LOADING DATA")
    print("=" * 100)

    df = pd.read_csv(INPUT_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    print("Dataset shape:", df.shape)
    print("Date range:", df["date"].min(), "to", df["date"].max())

    print("\nLoading best tuned configs...")
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        configs = json.load(f)

    print(json.dumps(configs, indent=2))

    models = build_models(configs)

    print("\n" + "=" * 100)
    print("CREATING EXPANDING-WINDOW SPLITS")
    print("=" * 100)

    folds = expanding_window_splits(
        n_samples=len(df),
        initial_train_size=180,
        val_size=24,
        step_size=12
    )

    print(f"Number of folds: {len(folds)}")

    all_results = []

    for fold_id, (train_start, train_end, val_start, val_end) in enumerate(folds, start=1):
        train_df = df.iloc[train_start:train_end].copy()
        val_df = df.iloc[val_start:val_end].copy()

        print(f"\nFold {fold_id}")
        print(f"Train: {train_df['date'].min().date()} to {train_df['date'].max().date()} ({len(train_df)} rows)")
        print(f"Val  : {val_df['date'].min().date()} to {val_df['date'].max().date()} ({len(val_df)} rows)")

        for model_name, model in models.items():
            metrics = run_single_fold(model, train_df, val_df)

            row = {
                "Fold": fold_id,
                "Model": model_name,
                "Train_Start": train_df["date"].min(),
                "Train_End": train_df["date"].max(),
                "Val_Start": val_df["date"].min(),
                "Val_End": val_df["date"].max(),
                "Train_Rows": len(train_df),
                "Val_Rows": len(val_df),
                "MAE": metrics["MAE"],
                "RMSE": metrics["RMSE"],
                "Directional_Accuracy": metrics["Directional_Accuracy"]
            }
            all_results.append(row)

            print(
                f"{model_name:<25} | "
                f"MAE={metrics['MAE']:.4f} | "
                f"RMSE={metrics['RMSE']:.4f} | "
                f"DA={metrics['Directional_Accuracy']:.4f}"
            )

    fold_results_df = pd.DataFrame(all_results)
    fold_results_df.to_csv(FOLD_RESULTS_PATH, index=False)

    print("\nSaved fold-level results to:")
    print(FOLD_RESULTS_PATH)

    print("\n" + "=" * 100)
    print("SUMMARY")
    print("=" * 100)

    summary_df = (
        fold_results_df
        .groupby("Model")[["MAE", "RMSE", "Directional_Accuracy"]]
        .agg(["mean", "std", "min", "max"])
    )

    # Flatten column names
    summary_df.columns = [
        f"{metric}_{stat}" for metric, stat in summary_df.columns
    ]
    summary_df = summary_df.reset_index()

    summary_df = summary_df.sort_values("RMSE_mean").reset_index(drop=True)
    summary_df.to_csv(SUMMARY_RESULTS_PATH, index=False)

    print(summary_df.to_string(index=False))

    print("\nSaved summary results to:")
    print(SUMMARY_RESULTS_PATH)

    print("\nBest model by average RMSE across folds:")
    print(summary_df.iloc[0].to_string())


if __name__ == "__main__":
    main()
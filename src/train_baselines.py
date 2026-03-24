from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")

pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 200)
pd.set_option("display.width", None)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "model_dataset_monthly.csv"
RESULTS_PATH = PROJECT_ROOT / "reports" / "tables" / "baseline_results.csv"
PREDICTIONS_DIR = PROJECT_ROOT / "reports" / "tables"

PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    true_sign = np.sign(y_true)
    pred_sign = np.sign(y_pred)
    return float((true_sign == pred_sign).mean())


def evaluate_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    da = directional_accuracy(y_true, y_pred)

    return {
        "MAE": mae,
        "RMSE": rmse,
        "Directional_Accuracy": da
    }


def time_split(df: pd.DataFrame, train_frac: float = 0.70, val_frac: float = 0.15):
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()

    return train_df, val_df, test_df


def prepare_features(df: pd.DataFrame):
    drop_cols = ["date", "target"]

    X = df.drop(columns=drop_cols, errors="ignore").copy()
    y = df["target"].copy()

    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    X = X[numeric_cols].copy()

    # Replace infinities with NaN so the imputer can handle them
    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y

def save_predictions(dates, y_true, y_pred, model_name: str, split_name: str):
    pred_df = pd.DataFrame({
        "date": dates,
        "actual": y_true,
        "predicted": y_pred
    })

    output_path = PREDICTIONS_DIR / f"{model_name.lower()}_{split_name}_predictions.csv"
    pred_df.to_csv(output_path, index=False)
    return output_path


def run_naive_baseline(train_df, val_df, test_df):
    val_pred = val_df["industrial_production_growth"].values
    test_pred = test_df["industrial_production_growth"].values

    val_true = val_df["target"].values
    test_true = test_df["target"].values

    val_metrics = evaluate_regression(val_true, val_pred)
    test_metrics = evaluate_regression(test_true, test_pred)

    save_predictions(val_df["date"], val_true, val_pred, "naive", "validation")
    save_predictions(test_df["date"], test_true, test_pred, "naive", "test")

    return {
        "Model": "NaivePersistence",
        "Validation_MAE": val_metrics["MAE"],
        "Validation_RMSE": val_metrics["RMSE"],
        "Validation_Directional_Accuracy": val_metrics["Directional_Accuracy"],
        "Test_MAE": test_metrics["MAE"],
        "Test_RMSE": test_metrics["RMSE"],
        "Test_Directional_Accuracy": test_metrics["Directional_Accuracy"]
    }


def train_and_evaluate_model(model_name, model, X_train, y_train, X_val, y_val, X_test, y_test, val_dates, test_dates):
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    val_metrics = evaluate_regression(y_val, val_pred)
    test_metrics = evaluate_regression(y_test, test_pred)

    save_predictions(val_dates, y_val, val_pred, model_name, "validation")
    save_predictions(test_dates, y_test, test_pred, model_name, "test")

    return {
        "Model": model_name,
        "Validation_MAE": val_metrics["MAE"],
        "Validation_RMSE": val_metrics["RMSE"],
        "Validation_Directional_Accuracy": val_metrics["Directional_Accuracy"],
        "Test_MAE": test_metrics["MAE"],
        "Test_RMSE": test_metrics["RMSE"],
        "Test_Directional_Accuracy": test_metrics["Directional_Accuracy"]
    }


def main():
    print("=" * 100)
    print("LOADING MODEL DATASET")
    print("=" * 100)

    df = pd.read_csv(INPUT_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    print("Dataset shape:", df.shape)
    print("Columns:", len(df.columns))
    print("Date range:", df["date"].min(), "to", df["date"].max())

    print("\nFirst 5 rows:")
    print(df.head().to_string())

    print("\n" + "=" * 100)
    print("TIME-BASED SPLIT")
    print("=" * 100)

    train_df, val_df, test_df = time_split(df, train_frac=0.70, val_frac=0.15)

    print(f"Train rows: {len(train_df)}")
    print(f"Validation rows: {len(val_df)}")
    print(f"Test rows: {len(test_df)}")

    print("\nTrain date range:", train_df["date"].min(), "to", train_df["date"].max())
    print("Validation date range:", val_df["date"].min(), "to", val_df["date"].max())
    print("Test date range:", test_df["date"].min(), "to", test_df["date"].max())

    print("\n" + "=" * 100)
    print("PREPARING FEATURES")
    print("=" * 100)

    X_train, y_train = prepare_features(train_df)
    X_val, y_val = prepare_features(val_df)
    X_test, y_test = prepare_features(test_df)

    print("\nInfinity check:")
    print("Train inf count:", np.isinf(X_train.to_numpy()).sum())
    print("Validation inf count:", np.isinf(X_val.to_numpy()).sum())
    print("Test inf count:", np.isinf(X_test.to_numpy()).sum())

    print("\nNaN count after replacing inf:")
    print("Train NaN count:", X_train.isna().sum().sum())
    print("Validation NaN count:", X_val.isna().sum().sum())
    print("Test NaN count:", X_test.isna().sum().sum())


    print("X_train shape:", X_train.shape)
    print("X_val shape:", X_val.shape)
    print("X_test shape:", X_test.shape)

    print("\nTarget summary (train):")
    print(y_train.describe().to_string())

    results = []

    print("\n" + "=" * 100)
    print("RUNNING NAIVE BASELINE")
    print("=" * 100)

    naive_result = run_naive_baseline(train_df, val_df, test_df)
    results.append(naive_result)
    print(pd.DataFrame([naive_result]).to_string(index=False))

    print("\n" + "=" * 100)
    print("RUNNING RIDGE REGRESSION")
    print("=" * 100)

    ridge_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=10.0))
    ])

    ridge_result = train_and_evaluate_model(
        model_name="Ridge",
        model=ridge_pipeline,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        val_dates=val_df["date"],
        test_dates=test_df["date"]
    )
    results.append(ridge_result)
    print(pd.DataFrame([ridge_result]).to_string(index=False))

    print("\n" + "=" * 100)
    print("RUNNING RANDOM FOREST")
    print("=" * 100)

    rf_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        ))
    ])

    rf_result = train_and_evaluate_model(
        model_name="RandomForest",
        model=rf_pipeline,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        val_dates=val_df["date"],
        test_dates=test_df["date"]
    )
    results.append(rf_result)
    print(pd.DataFrame([rf_result]).to_string(index=False))

    print("\n" + "=" * 100)
    print("RUNNING GRADIENT BOOSTING")
    print("=" * 100)

    gb_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.9,
            random_state=42
        ))
    ])

    gb_result = train_and_evaluate_model(
        model_name="GradientBoosting",
        model=gb_pipeline,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        val_dates=val_df["date"],
        test_dates=test_df["date"]
    )
    results.append(gb_result)
    print(pd.DataFrame([gb_result]).to_string(index=False))

    print("\n" + "=" * 100)
    print("FINAL COMPARISON")
    print("=" * 100)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by=["Validation_RMSE", "Validation_MAE"],
        ascending=[True, True]
    ).reset_index(drop=True)

    print(results_df.to_string(index=False))

    results_df.to_csv(RESULTS_PATH, index=False)

    print("\nSaved results to:")
    print(RESULTS_PATH)

    print("\nBest model on validation RMSE:")
    print(results_df.iloc[0].to_string())


if __name__ == "__main__":
    main()
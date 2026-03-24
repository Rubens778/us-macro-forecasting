from pathlib import Path
import warnings
import json

import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import ParameterGrid

warnings.filterwarnings("ignore")

pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 200)
pd.set_option("display.width", None)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "model_dataset_monthly.csv"

TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TUNING_RESULTS_PATH = TABLES_DIR / "tree_tuning_results.csv"
BEST_RESULTS_PATH = TABLES_DIR / "best_tree_model_results.csv"
RF_IMPORTANCE_PATH = TABLES_DIR / "random_forest_feature_importance.csv"
GB_IMPORTANCE_PATH = TABLES_DIR / "gradient_boosting_feature_importance.csv"
BEST_CONFIG_PATH = MODELS_DIR / "best_tree_configs.json"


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

    X = X.select_dtypes(include=["number"]).copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y


def fit_imputer(X_train: pd.DataFrame, X_val: pd.DataFrame, X_test: pd.DataFrame):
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
    X_test_imp = pd.DataFrame(
        imputer.transform(X_test),
        columns=X_test.columns,
        index=X_test.index
    )

    return X_train_imp, X_val_imp, X_test_imp


def save_predictions(dates, y_true, y_pred, model_name: str, split_name: str):
    out = pd.DataFrame({
        "date": dates,
        "actual": y_true,
        "predicted": y_pred
    })
    output_path = TABLES_DIR / f"{model_name.lower()}_{split_name}_predictions.csv"
    out.to_csv(output_path, index=False)
    return output_path


def run_model(model_name: str, model, X_train, y_train, X_val, y_val, X_test, y_test, val_dates, test_dates):
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    test_pred = model.predict(X_test)

    val_metrics = evaluate_regression(y_val, val_pred)
    test_metrics = evaluate_regression(y_test, test_pred)

    save_predictions(val_dates, y_val, val_pred, model_name, "validation")
    save_predictions(test_dates, y_test, test_pred, model_name, "test")

    result = {
        "Model": model_name,
        "Validation_MAE": val_metrics["MAE"],
        "Validation_RMSE": val_metrics["RMSE"],
        "Validation_Directional_Accuracy": val_metrics["Directional_Accuracy"],
        "Test_MAE": test_metrics["MAE"],
        "Test_RMSE": test_metrics["RMSE"],
        "Test_Directional_Accuracy": test_metrics["Directional_Accuracy"]
    }

    return result, model


def tune_random_forest(X_train, y_train, X_val, y_val):
    grid = {
        "n_estimators": [200, 400],
        "max_depth": [6, 8, 12],
        "min_samples_split": [5, 10],
        "min_samples_leaf": [2, 5],
        "max_features": ["sqrt", 0.5]
    }

    all_results = []
    best_score = np.inf
    best_params = None
    best_model = None

    for params in ParameterGrid(grid):
        model = RandomForestRegressor(
            random_state=42,
            n_jobs=-1,
            **params
        )
        model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        metrics = evaluate_regression(y_val, val_pred)

        row = {
            "Model": "RandomForest",
            **params,
            "Validation_MAE": metrics["MAE"],
            "Validation_RMSE": metrics["RMSE"],
            "Validation_Directional_Accuracy": metrics["Directional_Accuracy"]
        }
        all_results.append(row)

        if metrics["RMSE"] < best_score:
            best_score = metrics["RMSE"]
            best_params = params
            best_model = model

    return pd.DataFrame(all_results), best_params, best_model


def tune_gradient_boosting(X_train, y_train, X_val, y_val):
    grid = {
        "n_estimators": [200, 400],
        "learning_rate": [0.03, 0.05],
        "max_depth": [2, 3, 4],
        "subsample": [0.8, 0.9, 1.0],
        "min_samples_split": [5, 10],
        "min_samples_leaf": [2, 5]
    }

    all_results = []
    best_score = np.inf
    best_params = None
    best_model = None

    for params in ParameterGrid(grid):
        model = GradientBoostingRegressor(
            random_state=42,
            **params
        )
        model.fit(X_train, y_train)
        val_pred = model.predict(X_val)
        metrics = evaluate_regression(y_val, val_pred)

        row = {
            "Model": "GradientBoosting",
            **params,
            "Validation_MAE": metrics["MAE"],
            "Validation_RMSE": metrics["RMSE"],
            "Validation_Directional_Accuracy": metrics["Directional_Accuracy"]
        }
        all_results.append(row)

        if metrics["RMSE"] < best_score:
            best_score = metrics["RMSE"]
            best_params = params
            best_model = model

    return pd.DataFrame(all_results), best_params, best_model


def save_feature_importance(model, feature_names, output_path, model_name):
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    importance_df.to_csv(output_path, index=False)

    print(f"\nTop 20 features for {model_name}:")
    print(importance_df.head(20).to_string(index=False))

    return importance_df


def main():
    print("=" * 100)
    print("LOADING DATA")
    print("=" * 100)

    df = pd.read_csv(INPUT_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    print("Dataset shape:", df.shape)
    print("Date range:", df["date"].min(), "to", df["date"].max())

    train_df, val_df, test_df = time_split(df, train_frac=0.70, val_frac=0.15)

    print("\nTrain:", train_df["date"].min(), "to", train_df["date"].max(), f"({len(train_df)} rows)")
    print("Validation:", val_df["date"].min(), "to", val_df["date"].max(), f"({len(val_df)} rows)")
    print("Test:", test_df["date"].min(), "to", test_df["date"].max(), f"({len(test_df)} rows)")

    X_train, y_train = prepare_features(train_df)
    X_val, y_val = prepare_features(val_df)
    X_test, y_test = prepare_features(test_df)

    X_train, X_val, X_test = fit_imputer(X_train, X_val, X_test)

    print("\nFeature matrix shapes:")
    print("X_train:", X_train.shape)
    print("X_val:", X_val.shape)
    print("X_test:", X_test.shape)

    print("\n" + "=" * 100)
    print("TUNING RANDOM FOREST")
    print("=" * 100)

    rf_tuning_df, rf_best_params, _ = tune_random_forest(X_train, y_train, X_val, y_val)
    print("\nBest RandomForest params:")
    print(rf_best_params)

    print("\nTop RandomForest validation rows:")
    print(
        rf_tuning_df.sort_values(["Validation_RMSE", "Validation_MAE"])
        .head(10)
        .to_string(index=False)
    )

    print("\n" + "=" * 100)
    print("TUNING GRADIENT BOOSTING")
    print("=" * 100)

    gb_tuning_df, gb_best_params, _ = tune_gradient_boosting(X_train, y_train, X_val, y_val)
    print("\nBest GradientBoosting params:")
    print(gb_best_params)

    print("\nTop GradientBoosting validation rows:")
    print(
        gb_tuning_df.sort_values(["Validation_RMSE", "Validation_MAE"])
        .head(10)
        .to_string(index=False)
    )

    tuning_results_df = pd.concat([rf_tuning_df, gb_tuning_df], ignore_index=True)
    tuning_results_df = tuning_results_df.sort_values(["Validation_RMSE", "Validation_MAE"]).reset_index(drop=True)
    tuning_results_df.to_csv(TUNING_RESULTS_PATH, index=False)

    print("\nSaved tuning results to:")
    print(TUNING_RESULTS_PATH)

    print("\n" + "=" * 100)
    print("TRAINING BEST MODELS ON TRAIN SET / EVALUATING ON VAL + TEST")
    print("=" * 100)

    best_rf = RandomForestRegressor(random_state=42, n_jobs=-1, **rf_best_params)
    rf_result, fitted_rf = run_model(
        model_name="RandomForest_Tuned",
        model=best_rf,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        val_dates=val_df["date"],
        test_dates=test_df["date"]
    )

    best_gb = GradientBoostingRegressor(random_state=42, **gb_best_params)
    gb_result, fitted_gb = run_model(
        model_name="GradientBoosting_Tuned",
        model=best_gb,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        val_dates=val_df["date"],
        test_dates=test_df["date"]
    )

    best_results_df = pd.DataFrame([rf_result, gb_result]).sort_values(
        ["Validation_RMSE", "Validation_MAE"]
    ).reset_index(drop=True)

    print("\nBest tuned model comparison:")
    print(best_results_df.to_string(index=False))

    best_results_df.to_csv(BEST_RESULTS_PATH, index=False)

    print("\nSaved tuned model comparison to:")
    print(BEST_RESULTS_PATH)

    print("\n" + "=" * 100)
    print("FEATURE IMPORTANCE")
    print("=" * 100)

    rf_importance_df = save_feature_importance(
        fitted_rf, X_train.columns, RF_IMPORTANCE_PATH, "RandomForest_Tuned"
    )
    gb_importance_df = save_feature_importance(
        fitted_gb, X_train.columns, GB_IMPORTANCE_PATH, "GradientBoosting_Tuned"
    )

    best_configs = {
        "RandomForest_Tuned": rf_best_params,
        "GradientBoosting_Tuned": gb_best_params
    }

    with open(BEST_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(best_configs, f, indent=2)

    print("\nSaved best configs to:")
    print(BEST_CONFIG_PATH)

    print("\nOverall best tuned model by validation RMSE:")
    print(best_results_df.iloc[0].to_string())


if __name__ == "__main__":
    main()
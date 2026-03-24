from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "model_dataset_monthly.csv"
OUTPUT_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "model_dataset_selected.csv"
FEATURES_PATH = PROJECT_ROOT / "models" / "selected_features.txt"

# Config
TOP_N_FEATURES = 40


def load_data():
    df = pd.read_csv(INPUT_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def prepare_features(df):
    X = df.drop(columns=["date", "target"], errors="ignore")
    y = df["target"]

    X = X.select_dtypes(include=["number"])
    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y


def train_rf_for_importance(X, y):
    imputer = SimpleImputer(strategy="median")
    X_imp = imputer.fit_transform(X)

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=8,
        min_samples_split=5,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_imp, y)

    importances = pd.Series(model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=False)

    return importances


def main():
    print("=" * 80)
    print("FEATURE SELECTION")
    print("=" * 80)

    df = load_data()
    X, y = prepare_features(df)

    print("Training Random Forest for feature importance...")
    importances = train_rf_for_importance(X, y)

    print("\nTop 20 features:")
    print(importances.head(20))

    selected_features = importances.head(TOP_N_FEATURES).index.tolist()

    print(f"\nSelected top {TOP_N_FEATURES} features")

    # Save feature list
    with open(FEATURES_PATH, "w") as f:
        for feat in selected_features:
            f.write(feat + "\n")

    print("Saved selected features to:", FEATURES_PATH)

    # Build reduced dataset
    reduced_df = df[["date", "target"] + selected_features].copy()
    reduced_df.to_csv(OUTPUT_DATA_PATH, index=False)

    print("Saved reduced dataset to:", OUTPUT_DATA_PATH)
    print("New shape:", reduced_df.shape)


if __name__ == "__main__":
    main()
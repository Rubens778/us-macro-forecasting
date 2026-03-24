from pathlib import Path
import pandas as pd
import numpy as np

pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 200)
pd.set_option("display.width", None)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "monthly_dataset.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "model_dataset_monthly.csv"

df = pd.read_csv(INPUT_PATH, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

print("INITIAL DATA")
print("Shape:", df.shape)

df["target"] = df["industrial_production_growth"].shift(-1)

exclude_cols = [
    "date",
    "target",
    "industrial_production_growth"
]

feature_cols = [col for col in df.columns if col not in exclude_cols]

lags = [1, 2, 3, 6, 12]

for col in feature_cols:
    for lag in lags:
        df[f"{col}_lag{lag}"] = df[col].shift(lag)

rolling_windows = [3, 6, 12]

for col in feature_cols:
    for window in rolling_windows:
        df[f"{col}_rollmean_{window}"] = df[col].shift(1).rolling(window).mean()
        df[f"{col}_rollstd_{window}"] = df[col].shift(1).rolling(window).std()


for col in feature_cols:
    df[f"{col}_diff_1"] = df[col] - df[col].shift(1)
    df[f"{col}_diff_3"] = df[col] - df[col].shift(3)

    df[f"{col}_pct_1"] = df[col].pct_change(1) * 100
    df[f"{col}_pct_3"] = df[col].pct_change(3) * 100

# Yield curve inversion indicator
df["yield_inversion"] = (df["yield_spread"] < 0).astype(int)

# Volatility of target
df["target_volatility_6"] = df["industrial_production_growth"].shift(1).rolling(6).std()


print("\nMissing BEFORE:")
print(df.isna().sum().sort_values(ascending=False).head(15))

df = df.ffill()

df = df.dropna().reset_index(drop=True)

print("\nMissing AFTER:")
print(df.isna().sum().sum())

print("\nFinal shape:", df.shape)
print("Number of features:", len(df.columns))

print("\nFirst rows:")
print(df.head().to_string())


df.to_csv(OUTPUT_PATH, index=False)

print("\nSaved to:", OUTPUT_PATH)
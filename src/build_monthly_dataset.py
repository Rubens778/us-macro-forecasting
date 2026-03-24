from pathlib import Path
import pandas as pd
import numpy as np

pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 200)
pd.set_option("display.width", None)

project_root = Path(__file__).resolve().parents[1]
input_path = project_root / "data" / "raw" / "macro_data.csv"
output_path = project_root / "data" / "processed" / "monthly_dataset.csv"

# Load raw data
df = pd.read_csv(input_path, parse_dates=["date"])
df = df.sort_values("date").set_index("date")

# Keep only modern monthly period
df = df[df.index >= "1980-01-01"].copy()

# Keep monthly rows only
# GDP is quarterly, so it will naturally remain sparse. We do not use it as target now.
monthly_features = [
    "cpi",
    "unemployment",
    "industrial_production",
    "fed_rate",
    "m2",
    "retail_sales",
    "housing",
    "sentiment",
    "rate_10y",
    "rate_2y"
]

monthly_df = df[monthly_features].copy()

# Drop rows where all monthly features are missing
monthly_df = monthly_df.dropna(how="all").copy()

# Create yield spread
monthly_df["yield_spread"] = monthly_df["rate_10y"] - monthly_df["rate_2y"]

# Create target: monthly industrial production growth (%)
monthly_df["industrial_production_growth"] = monthly_df["industrial_production"].pct_change() * 100

# Optional additional targets
monthly_df["industrial_production_growth_3m"] = monthly_df["industrial_production"].pct_change(periods=3) * 100
monthly_df["industrial_production_growth_12m"] = monthly_df["industrial_production"].pct_change(periods=12) * 100

# Add calendar features
monthly_df["year"] = monthly_df.index.year
monthly_df["month"] = monthly_df.index.month

# Reset index for saving
monthly_df = monthly_df.reset_index()

# Save
monthly_df.to_csv(output_path, index=False)

print("Saved monthly dataset to:")
print(output_path)

print("\nShape:")
print(monthly_df.shape)

print("\nColumns:")
print(monthly_df.columns.tolist())

print("\nFirst 10 rows:")
print(monthly_df.head(10).to_string())

print("\nMissing values:")
print(monthly_df.isna().sum().to_string())
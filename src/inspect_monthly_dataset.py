from pathlib import Path
import pandas as pd

pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 200)
pd.set_option("display.width", None)

project_root = Path(__file__).resolve().parents[1]
input_path = project_root / "data" / "processed" / "monthly_dataset.csv"

df = pd.read_csv(input_path, parse_dates=["date"])
df = df.sort_values("date")

print("="*80)
print("BASIC INFO")
print("="*80)

print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

print("\nDate range:")
print(df["date"].min(), "to", df["date"].max())

print("\n" + "="*80)
print("MISSING VALUES")
print("="*80)

print(df.isna().sum().to_string())

print("\n" + "="*80)
print("TARGET STATISTICS")
print("="*80)

print(df["industrial_production_growth"].describe().to_string())

print("\n" + "="*80)
print("TARGET SAMPLE")
print("="*80)

print(df[["date", "industrial_production_growth"]].head(20).to_string())

print("\n" + "="*80)
print("FEATURE CORRELATIONS (with target)")
print("="*80)

numeric_df = df.select_dtypes(include=["number"])
corr = numeric_df.corr()["industrial_production_growth"].sort_values(ascending=False)
print(corr.to_string())
from pathlib import Path
import pandas as pd

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_colwidth", None)

project_root = Path(__file__).resolve().parents[1]
file_path = project_root / "data" / "raw" / "macro_data.csv"

df = pd.read_csv(file_path, parse_dates=["date"])
df = df.sort_values("date")

print("Shape:")
print(df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nDate range:")
print(df["date"].min(), "to", df["date"].max())

print("\nNon-null counts:")
print(df.notna().sum().to_string())

print("\nRows with GDP present:")
print(df[df["gdp"].notna()].to_string())

print("\nFull raw dataset:")
print(df.to_string())
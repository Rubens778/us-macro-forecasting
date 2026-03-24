from pathlib import Path
from fredapi import Fred
import pandas as pd

fred = Fred(api_key='3d5b77a1a9dd0fe808447baa884ac45b')

series = {
    "gdp": "GDP",
    "cpi": "CPIAUCSL",
    "unemployment": "UNRATE",
    "industrial_production": "INDPRO",
    "fed_rate": "FEDFUNDS",
    "m2": "M2SL",
    "retail_sales": "RSAFS",
    "housing": "HOUST",
    "sentiment": "UMCSENT",
    "rate_10y": "GS10",
    "rate_2y": "GS2"
}

data = {}

for name, code in series.items():
    print(f"Downloading {name}...")
    data[name] = fred.get_series(code)

df = pd.DataFrame(data)
df.index.name = "date"

project_root = Path(__file__).resolve().parents[1]
output_path = project_root / "data" / "raw" / "macro_data.csv"

df.to_csv(output_path)

print("\nSaved to:", output_path)
print("\nFirst 10 rows:")
print(df.head(10))
print("\nLast 10 rows:")
print(df.tail(10))
print("\nMissing values per column:")
print(df.isna().sum())
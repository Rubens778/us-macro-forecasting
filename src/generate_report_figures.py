from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# -----------------------------
# Paths
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = PROJECT_ROOT / "data" / "processed" / "model_dataset_selected.csv"
RF_FOLD_PATH = PROJECT_ROOT / "reports" / "tables" / "rolling_backtest_fold_results.csv"
GRU_TEST_PATH = PROJECT_ROOT / "reports" / "tables" / "gru_test_predictions.csv"
GRU_VAL_PATH = PROJECT_ROOT / "reports" / "tables" / "gru_validation_predictions.csv"

FIG_DIR = PROJECT_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 1. Target over time
df = pd.read_csv(DATA_PATH, parse_dates=["date"])

plt.figure(figsize=(12, 5))
plt.plot(df["date"], df["target"])
plt.title("Industrial Production Growth (Target)")
plt.xlabel("Date")
plt.ylabel("Growth")
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "target_over_time.png")
plt.close()

# 2. Rolling RMSE by fold
fold_df = pd.read_csv(RF_FOLD_PATH)

plt.figure(figsize=(10, 5))
for model in fold_df["Model"].unique():
    subset = fold_df[fold_df["Model"] == model]
    plt.plot(subset["Fold"], subset["RMSE"], label=model)

plt.title("Rolling Backtest RMSE per Fold")
plt.xlabel("Fold")
plt.ylabel("RMSE")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "rolling_rmse.png")
plt.close()

# 3. Directional accuracy by fold
plt.figure(figsize=(10, 5))
for model in fold_df["Model"].unique():
    subset = fold_df[fold_df["Model"] == model]
    plt.plot(subset["Fold"], subset["Directional_Accuracy"], label=model)

plt.title("Directional Accuracy per Fold")
plt.xlabel("Fold")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "rolling_directional_accuracy.png")
plt.close()

# 4. GRU predictions vs actual (test)
gru_test = pd.read_csv(GRU_TEST_PATH, parse_dates=["date"])

plt.figure(figsize=(12, 5))
plt.plot(gru_test["date"], gru_test["actual"], label="Actual")
plt.plot(gru_test["date"], gru_test["predicted"], label="GRU Prediction")
plt.title("GRU Predictions vs Actual (Test)")
plt.xlabel("Date")
plt.ylabel("Target")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "gru_test_vs_actual.png")
plt.close()

# 5. GRU predictions vs actual (validation)
gru_val = pd.read_csv(GRU_VAL_PATH, parse_dates=["date"])

plt.figure(figsize=(12, 5))
plt.plot(gru_val["date"], gru_val["actual"], label="Actual")
plt.plot(gru_val["date"], gru_val["predicted"], label="GRU Prediction")
plt.title("GRU Predictions vs Actual (Validation)")
plt.xlabel("Date")
plt.ylabel("Target")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "gru_validation_vs_actual.png")
plt.close()

# 6. GRU residuals
residuals = gru_test["actual"] - gru_test["predicted"]

plt.figure(figsize=(12, 4))
plt.plot(gru_test["date"], residuals)
plt.axhline(0)
plt.title("GRU Residuals Over Time")
plt.xlabel("Date")
plt.ylabel("Residual")
plt.grid(True)
plt.tight_layout()
plt.savefig(FIG_DIR / "gru_residuals.png")
plt.close()

# 7. Distribution of target
plt.figure(figsize=(8, 4))
plt.hist(df["target"], bins=40)
plt.title("Distribution of Target Variable")
plt.xlabel("Value")
plt.ylabel("Frequency")
plt.tight_layout()
plt.savefig(FIG_DIR / "target_distribution.png")
plt.close()

print("All figures generated successfully.")
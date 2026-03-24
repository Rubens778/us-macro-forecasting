from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import GRU, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", 200)
pd.set_option("display.width", None)

# Reproducibility
SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_ROOT / "data" / "processed" / "model_dataset_selected.csv"

TABLES_DIR = PROJECT_ROOT / "reports" / "tables"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
MODELS_DIR = PROJECT_ROOT / "models"

TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_PATH = TABLES_DIR / "gru_results.csv"
TEST_PRED_PATH = TABLES_DIR / "gru_test_predictions.csv"
VAL_PRED_PATH = TABLES_DIR / "gru_validation_predictions.csv"
HISTORY_PATH = TABLES_DIR / "gru_training_history.csv"
CONFIG_PATH = MODELS_DIR / "gru_config.json"

LOSS_FIG_PATH = FIGURES_DIR / "gru_loss_curve.png"
TEST_PRED_FIG_PATH = FIGURES_DIR / "gru_test_predictions.png"
VAL_PRED_FIG_PATH = FIGURES_DIR / "gru_validation_predictions.png"
TEST_RESIDUAL_FIG_PATH = FIGURES_DIR / "gru_test_residuals.png"

# Config

SEQUENCE_LENGTH = 12
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15

BATCH_SIZE = 16
EPOCHS = 80
GRU_UNITS = 24
DROPOUT_RATE = 0.15
LEARNING_RATE = 0.001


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


def prepare_tabular_data(df: pd.DataFrame):
    X = df.drop(columns=["date", "target"], errors="ignore").copy()
    y = df["target"].copy()

    X = X.select_dtypes(include=["number"]).copy()
    X = X.replace([np.inf, -np.inf], np.nan)

    return X, y


def fit_feature_preprocessors(X_train, X_val, X_test):
    imputer = SimpleImputer(strategy="median")

    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_val_imp = pd.DataFrame(imputer.transform(X_val), columns=X_val.columns, index=X_val.index)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)

    x_scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(x_scaler.fit_transform(X_train_imp), columns=X_train_imp.columns, index=X_train_imp.index)
    X_val_scaled = pd.DataFrame(x_scaler.transform(X_val_imp), columns=X_val_imp.columns, index=X_val_imp.index)
    X_test_scaled = pd.DataFrame(x_scaler.transform(X_test_imp), columns=X_test_imp.columns, index=X_test_imp.index)

    return X_train_scaled, X_val_scaled, X_test_scaled, imputer, x_scaler


def scale_target(y_train, y_val, y_test):
    y_scaler = StandardScaler()

    y_train_scaled = y_scaler.fit_transform(y_train.to_numpy().reshape(-1, 1)).flatten()
    y_val_scaled = y_scaler.transform(y_val.to_numpy().reshape(-1, 1)).flatten()
    y_test_scaled = y_scaler.transform(y_test.to_numpy().reshape(-1, 1)).flatten()

    return y_train_scaled, y_val_scaled, y_test_scaled, y_scaler


def create_sequences(X: pd.DataFrame, y: np.ndarray, dates: pd.Series, seq_len: int):
    X_values = X.to_numpy(dtype=np.float32)
    y_values = np.array(y, dtype=np.float32)
    date_values = pd.to_datetime(dates).to_numpy()

    X_seq, y_seq, d_seq = [], [], []

    for i in range(seq_len, len(X_values)):
        X_seq.append(X_values[i - seq_len:i])
        y_seq.append(y_values[i])
        d_seq.append(date_values[i])

    return np.array(X_seq), np.array(y_seq), np.array(d_seq)


def build_gru_model(input_shape):
    model = Sequential([
        GRU(GRU_UNITS, input_shape=input_shape),
        Dropout(DROPOUT_RATE),
        Dense(16, activation="relu"),
        Dense(1)
    ])

    optimizer = tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE)

    model.compile(
        optimizer=optimizer,
        loss="mse",
        metrics=["mae"]
    )
    return model


def inverse_transform_target(y_scaled, scaler):
    return scaler.inverse_transform(np.array(y_scaled).reshape(-1, 1)).flatten()


def plot_loss(history_df: pd.DataFrame):
    plt.figure(figsize=(10, 5))
    plt.plot(history_df["loss"], label="Train Loss")
    plt.plot(history_df["val_loss"], label="Validation Loss")
    plt.title("GRU Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(LOSS_FIG_PATH)
    plt.close()


def plot_predictions(pred_df: pd.DataFrame, output_path: Path, title: str):
    plt.figure(figsize=(12, 5))
    plt.plot(pred_df["date"], pred_df["actual"], label="Actual")
    plt.plot(pred_df["date"], pred_df["predicted"], label="Predicted")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Target")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_residuals(pred_df: pd.DataFrame, output_path: Path, title: str):
    residuals = pred_df["actual"] - pred_df["predicted"]
    plt.figure(figsize=(12, 4))
    plt.plot(pred_df["date"], residuals)
    plt.axhline(0)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Residual")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    print("=" * 100)
    print("LOADING SELECTED DATASET")
    print("=" * 100)

    df = pd.read_csv(INPUT_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    print("Dataset shape:", df.shape)
    print("Date range:", df["date"].min(), "to", df["date"].max())

    train_df, val_df, test_df = time_split(df, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC)

    print("\nTrain rows:", len(train_df))
    print("Validation rows:", len(val_df))
    print("Test rows:", len(test_df))

    X_train_tab, y_train = prepare_tabular_data(train_df)
    X_val_tab, y_val = prepare_tabular_data(val_df)
    X_test_tab, y_test = prepare_tabular_data(test_df)

    X_train_scaled, X_val_scaled, X_test_scaled, _, x_scaler = fit_feature_preprocessors(
        X_train_tab, X_val_tab, X_test_tab
    )

    y_train_scaled, y_val_scaled, y_test_scaled, y_scaler = scale_target(y_train, y_val, y_test)

    X_train_seq, y_train_seq, d_train_seq = create_sequences(
        X_train_scaled, y_train_scaled, train_df["date"], SEQUENCE_LENGTH
    )
    X_val_seq, y_val_seq, d_val_seq = create_sequences(
        X_val_scaled, y_val_scaled, val_df["date"], SEQUENCE_LENGTH
    )
    X_test_seq, y_test_seq, d_test_seq = create_sequences(
        X_test_scaled, y_test_scaled, test_df["date"], SEQUENCE_LENGTH
    )

    print("\nSequence shapes:")
    print("X_train_seq:", X_train_seq.shape)
    print("X_val_seq:", X_val_seq.shape)
    print("X_test_seq:", X_test_seq.shape)

    model = build_gru_model(input_shape=(X_train_seq.shape[1], X_train_seq.shape[2]))
    model.summary()

    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=10,
            restore_best_weights=True
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=5,
            min_lr=1e-5
        )
    ]

    print("\n" + "=" * 100)
    print("TRAINING GRU")
    print("=" * 100)

    history = model.fit(
        X_train_seq,
        y_train_seq,
        validation_data=(X_val_seq, y_val_seq),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        verbose=1,
        callbacks=callbacks
    )

    history_df = pd.DataFrame(history.history)
    history_df.to_csv(HISTORY_PATH, index=False)
    plot_loss(history_df)

    val_pred_scaled = model.predict(X_val_seq).flatten()
    test_pred_scaled = model.predict(X_test_seq).flatten()

    val_pred = inverse_transform_target(val_pred_scaled, y_scaler)
    test_pred = inverse_transform_target(test_pred_scaled, y_scaler)

    y_val_true = inverse_transform_target(y_val_seq, y_scaler)
    y_test_true = inverse_transform_target(y_test_seq, y_scaler)

    val_metrics = evaluate_regression(y_val_true, val_pred)
    test_metrics = evaluate_regression(y_test_true, test_pred)

    val_pred_df = pd.DataFrame({
        "date": pd.to_datetime(d_val_seq),
        "actual": y_val_true,
        "predicted": val_pred
    })
    test_pred_df = pd.DataFrame({
        "date": pd.to_datetime(d_test_seq),
        "actual": y_test_true,
        "predicted": test_pred
    })

    val_pred_df.to_csv(VAL_PRED_PATH, index=False)
    test_pred_df.to_csv(TEST_PRED_PATH, index=False)

    plot_predictions(val_pred_df, VAL_PRED_FIG_PATH, "GRU Predictions vs Actual (Validation)")
    plot_predictions(test_pred_df, TEST_PRED_FIG_PATH, "GRU Predictions vs Actual (Test)")
    plot_residuals(test_pred_df, TEST_RESIDUAL_FIG_PATH, "GRU Residuals (Test)")

    results_df = pd.DataFrame([{
        "Model": "GRU_12M_TargetScaled",
        "Validation_MAE": val_metrics["MAE"],
        "Validation_RMSE": val_metrics["RMSE"],
        "Validation_Directional_Accuracy": val_metrics["Directional_Accuracy"],
        "Test_MAE": test_metrics["MAE"],
        "Test_RMSE": test_metrics["RMSE"],
        "Test_Directional_Accuracy": test_metrics["Directional_Accuracy"]
    }])

    results_df.to_csv(RESULTS_PATH, index=False)

    config = {
        "sequence_length": SEQUENCE_LENGTH,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "gru_units": GRU_UNITS,
        "dropout_rate": DROPOUT_RATE,
        "learning_rate": LEARNING_RATE,
        "input_feature_count": int(X_train_seq.shape[2])
    }

    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("\n" + "=" * 100)
    print("FINAL RESULTS")
    print("=" * 100)
    print(results_df.to_string(index=False))

    print("\nSaved:")
    print("Results:", RESULTS_PATH)
    print("Validation predictions:", VAL_PRED_PATH)
    print("Test predictions:", TEST_PRED_PATH)
    print("History:", HISTORY_PATH)
    print("Loss figure:", LOSS_FIG_PATH)
    print("Validation figure:", VAL_PRED_FIG_PATH)
    print("Test figure:", TEST_PRED_FIG_PATH)
    print("Residual figure:", TEST_RESIDUAL_FIG_PATH)
    print("Config:", CONFIG_PATH)


if __name__ == "__main__":
    main()
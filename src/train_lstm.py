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
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

warnings.filterwarnings("ignore")

pd.set_option("display.max_columns", 200)
pd.set_option("display.width", None)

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

RESULTS_PATH = TABLES_DIR / "lstm_results.csv"
TEST_PRED_PATH = TABLES_DIR / "lstm_test_predictions.csv"
HISTORY_PATH = TABLES_DIR / "lstm_training_history.csv"
CONFIG_PATH = MODELS_DIR / "lstm_config.json"
LOSS_FIG_PATH = FIGURES_DIR / "lstm_loss_curve.png"
PRED_FIG_PATH = FIGURES_DIR / "lstm_test_predictions.png"


SEQUENCE_LENGTH = 12
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15

BATCH_SIZE = 16
EPOCHS = 80
LSTM_UNITS_1 = 32
LSTM_UNITS_2 = 16
DROPOUT_RATE = 0.20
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


def fit_preprocessors(X_train, X_val, X_test):
    imputer = SimpleImputer(strategy="median")

    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns, index=X_train.index)
    X_val_imp = pd.DataFrame(imputer.transform(X_val), columns=X_val.columns, index=X_val.index)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns, index=X_test.index)

    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train_imp), columns=X_train_imp.columns, index=X_train_imp.index)
    X_val_scaled = pd.DataFrame(scaler.transform(X_val_imp), columns=X_val_imp.columns, index=X_val_imp.index)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test_imp), columns=X_test_imp.columns, index=X_test_imp.index)

    return X_train_scaled, X_val_scaled, X_test_scaled, imputer, scaler


def create_sequences(X: pd.DataFrame, y: pd.Series, dates: pd.Series, seq_len: int):
    X_values = X.to_numpy(dtype=np.float32)
    y_values = y.to_numpy(dtype=np.float32)
    date_values = pd.to_datetime(dates).to_numpy()

    X_seq, y_seq, d_seq = [], [], []

    for i in range(seq_len, len(X_values)):
        X_seq.append(X_values[i - seq_len:i])
        y_seq.append(y_values[i])
        d_seq.append(date_values[i])

    return np.array(X_seq), np.array(y_seq), np.array(d_seq)


def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(LSTM_UNITS_1, return_sequences=True, input_shape=input_shape),
        Dropout(DROPOUT_RATE),
        LSTM(LSTM_UNITS_2),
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


def plot_loss(history_df: pd.DataFrame):
    plt.figure(figsize=(10, 5))
    plt.plot(history_df["loss"], label="Train Loss")
    plt.plot(history_df["val_loss"], label="Validation Loss")
    plt.title("LSTM Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(LOSS_FIG_PATH)
    plt.close()


def plot_predictions(pred_df: pd.DataFrame):
    plt.figure(figsize=(12, 5))
    plt.plot(pred_df["date"], pred_df["actual"], label="Actual")
    plt.plot(pred_df["date"], pred_df["predicted"], label="Predicted")
    plt.title("LSTM Predictions vs Actual (Test)")
    plt.xlabel("Date")
    plt.ylabel("Target")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PRED_FIG_PATH)
    plt.close()


def main():
    print("=" * 100)
    print("LOADING SELECTED DATASET")
    print("=" * 100)

    df = pd.read_csv(INPUT_PATH, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)

    print("Dataset shape:", df.shape)
    print("Date range:", df["date"].min(), "to", df["date"].max())

    # Split data chronologically

    train_df, val_df, test_df = time_split(df, train_frac=TRAIN_FRAC, val_frac=VAL_FRAC)

    print("\nTrain rows:", len(train_df))
    print("Validation rows:", len(val_df))
    print("Test rows:", len(test_df))

    print("Train date range:", train_df["date"].min(), "to", train_df["date"].max())
    print("Validation date range:", val_df["date"].min(), "to", val_df["date"].max())
    print("Test date range:", test_df["date"].min(), "to", test_df["date"].max())

    # Prepare tabular features
    X_train_tab, y_train = prepare_tabular_data(train_df)
    X_val_tab, y_val = prepare_tabular_data(val_df)
    X_test_tab, y_test = prepare_tabular_data(test_df)

    X_train_scaled, X_val_scaled, X_test_scaled, imputer, scaler = fit_preprocessors(
        X_train_tab, X_val_tab, X_test_tab
    )

    print("\nTabular shapes:")
    print("X_train:", X_train_scaled.shape)
    print("X_val:", X_val_scaled.shape)
    print("X_test:", X_test_scaled.shape)

    # Create sequences
    X_train_seq, y_train_seq, d_train_seq = create_sequences(
        X_train_scaled, y_train, train_df["date"], SEQUENCE_LENGTH
    )
    X_val_seq, y_val_seq, d_val_seq = create_sequences(
        X_val_scaled, y_val, val_df["date"], SEQUENCE_LENGTH
    )
    X_test_seq, y_test_seq, d_test_seq = create_sequences(
        X_test_scaled, y_test, test_df["date"], SEQUENCE_LENGTH
    )

    print("\nSequence shapes:")
    print("X_train_seq:", X_train_seq.shape)
    print("X_val_seq:", X_val_seq.shape)
    print("X_test_seq:", X_test_seq.shape)

    # Build model
    model = build_lstm_model(input_shape=(X_train_seq.shape[1], X_train_seq.shape[2]))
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

    # Train
    print("\n" + "=" * 100)
    print("TRAINING LSTM")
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

    # Predict
    val_pred = model.predict(X_val_seq).flatten()
    test_pred = model.predict(X_test_seq).flatten()

    val_metrics = evaluate_regression(y_val_seq, val_pred)
    test_metrics = evaluate_regression(y_test_seq, test_pred)

    # Save predictions
    pred_df = pd.DataFrame({
        "date": pd.to_datetime(d_test_seq),
        "actual": y_test_seq,
        "predicted": test_pred
    })
    pred_df.to_csv(TEST_PRED_PATH, index=False)
    plot_predictions(pred_df)

    # Save results
    results_df = pd.DataFrame([{
        "Model": "LSTM_12M",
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
        "lstm_units_1": LSTM_UNITS_1,
        "lstm_units_2": LSTM_UNITS_2,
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
    print("Predictions:", TEST_PRED_PATH)
    print("History:", HISTORY_PATH)
    print("Loss figure:", LOSS_FIG_PATH)
    print("Prediction figure:", PRED_FIG_PATH)
    print("Config:", CONFIG_PATH)


if __name__ == "__main__":
    main()

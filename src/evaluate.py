# src/evaluate.py

import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import mean_absolute_error, mean_squared_error
from models import TimeSeriesDataset, LSTMModel, get_xgboost_model
from feature_engineering import create_features


TARGET = "Global_active_power"
DATA_PATH = "data/processed/processed_data.csv"
SCALER_PATH = "data/processed/scaler.pkl"
RESULTS_DIR = "results"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BEST_PARAMS = {
    "window_size": 47,
    "hidden_size": 32,
    "num_layers": 3,
    "dropout": 0.13836721969277532,
    "lr": 0.0035448036717785356
}


def quantile_loss(y_true, y_pred, q):
    error = y_true - y_pred
    return np.mean(np.maximum(q * error, (q - 1) * error))


def main():

    os.makedirs(RESULTS_DIR, exist_ok=True)

    scaler = joblib.load(SCALER_PATH)
    df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)

    train_df = df[df["split"] == "train"].drop(columns=["split"])
    test_df = df[df["split"] == "test"].drop(columns=["split"])

    # ==========================================================
    # BASELINE MODEL (XGBoost)
    # ==========================================================
    train_fe = create_features(train_df.copy(), TARGET)
    test_fe = create_features(test_df.copy(), TARGET)

    X_train_xgb = train_fe.drop(columns=[TARGET])
    y_train_xgb = train_fe[TARGET]

    X_test_xgb = test_fe.drop(columns=[TARGET])
    y_test_xgb = test_fe[TARGET]

    xgb_model = get_xgboost_model()
    xgb_model.fit(X_train_xgb, y_train_xgb)

    baseline_preds = xgb_model.predict(X_test_xgb)

    baseline_mae = mean_absolute_error(y_test_xgb, baseline_preds)
    baseline_rmse = np.sqrt(mean_squared_error(y_test_xgb, baseline_preds))
    baseline_mape = np.mean(
        np.abs((y_test_xgb - baseline_preds) / y_test_xgb)
    ) * 100

    # ==========================================================
    # DEEP LEARNING MODEL (LSTM)
    # ==========================================================
    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]

    X_test = test_df.drop(columns=[TARGET])
    y_test = test_df[TARGET]

    train_dataset = TimeSeriesDataset(
        X_train, y_train, BEST_PARAMS["window_size"]
    )
    test_dataset = TimeSeriesDataset(
        X_test, y_test, BEST_PARAMS["window_size"]
    )

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    model = LSTMModel(
        input_size=X_train.shape[1],
        hidden_size=BEST_PARAMS["hidden_size"],
        num_layers=BEST_PARAMS["num_layers"],
        dropout=BEST_PARAMS["dropout"]
    ).to(DEVICE)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=BEST_PARAMS["lr"])

    print("Training final LSTM model...")

    for epoch in range(10):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

    # ==========================================================
    # EVALUATION
    # ==========================================================
    model.eval()
    predictions = []
    actuals = []

    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            X_batch = X_batch.to(DEVICE)
            outputs = model(X_batch)

            outputs = outputs.view(-1)
            y_batch = y_batch.view(-1)

            predictions.extend(outputs.cpu().numpy())
            actuals.extend(y_batch.cpu().numpy())

    predictions = np.array(predictions)
    actuals = np.array(actuals)

    # ==========================================================
    # INVERSE SCALING
    # ==========================================================
    n_features = scaler.mean_.shape[0]

    dummy_actual = np.zeros((len(actuals), n_features - 1))
    dummy_pred = np.zeros((len(predictions), n_features - 1))

    actual_full = np.column_stack([actuals, dummy_actual])
    pred_full = np.column_stack([predictions, dummy_pred])

    actual_inv = scaler.inverse_transform(actual_full)[:, 0]
    pred_inv = scaler.inverse_transform(pred_full)[:, 0]

    # ==========================================================
    # DL METRICS
    # ==========================================================
    dl_mae = mean_absolute_error(actual_inv, pred_inv)
    dl_rmse = np.sqrt(mean_squared_error(actual_inv, pred_inv))
    dl_mape = np.mean(
        np.abs((actual_inv - pred_inv) / actual_inv)
    ) * 100

    q50 = quantile_loss(actual_inv, pred_inv, 0.5)
    q95 = quantile_loss(actual_inv, pred_inv, 0.95)

    # ==========================================================
    # SAVE METRICS.JSON (STRICT FORMAT)
    # ==========================================================
    metrics = {
        "deep_learning_model": {
            "mae": float(dl_mae),
            "rmse": float(dl_rmse),
            "mape": float(dl_mape),
            "quantile_loss_p50": float(q50),
            "quantile_loss_p95": float(q95)
        },
        "baseline_model": {
            "mae": float(baseline_mae),
            "rmse": float(baseline_rmse),
            "mape": float(baseline_mape)
        }
    }

    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)

    # ==========================================================
    # PREDICTION INTERVALS (95% CI)
    # ==========================================================
    residuals = actual_inv - pred_inv
    std_dev = np.std(residuals)

    lower_bound = pred_inv - 1.96 * std_dev
    upper_bound = pred_inv + 1.96 * std_dev

    # ==========================================================
    # SAVE FORECASTS.CSV (STRICT SCHEMA)
    # ==========================================================
    timestamps = test_df.index[-len(actual_inv):]

    forecast_df = pd.DataFrame({
        "timestamp": timestamps.astype(str),
        "actual": actual_inv,
        "prediction": pred_inv,
        "lower_bound": lower_bound,
        "upper_bound": upper_bound
    })

    forecast_df.to_csv(
        os.path.join(RESULTS_DIR, "forecasts.csv"),
        index=False
    )

    # ==========================================================
    # PLOT WITH CONFIDENCE BAND
    # ==========================================================
    plt.figure(figsize=(12, 6))

    plt.plot(timestamps[:500], actual_inv[:500], label="Actual")
    plt.plot(timestamps[:500], pred_inv[:500], label="Prediction")

    plt.fill_between(
        timestamps[:500],
        lower_bound[:500],
        upper_bound[:500],
        alpha=0.3,
        label="95% Confidence Interval"
    )

    plt.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()

    plt.savefig(
        os.path.join(RESULTS_DIR, "forecast_visualization.png")
    )

    print("Evaluation completed successfully.")
    print("metrics.json, forecasts.csv, forecast_visualization.png generated.")


if __name__ == "__main__":
    main()
# src/train.py

import os
import logging
import optuna
import wandb
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from sklearn.metrics import mean_squared_error

from feature_engineering import create_features
from models import get_xgboost_model, TimeSeriesDataset, LSTMModel


TARGET = "Global_active_power"
DATA_PATH = "data/processed/processed_data.csv"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

LOG_DIR = "logs"
LOG_FILE = os.path.join(LOG_DIR, "training.log")


# ==========================================================
# SETUP LOGGING
# ==========================================================
def setup_logging():
    os.makedirs(LOG_DIR, exist_ok=True)

    logging.basicConfig(
        filename=LOG_FILE,
        level=logging.INFO,
        format="%(asctime)s - %(message)s"
    )

    logging.info("===== TRAINING SESSION STARTED =====")


# ==========================================================
# WALK-FORWARD SPLITS
# ==========================================================
def walk_forward_splits(df, n_folds=3):

    total_size = len(df)
    fold_size = int(total_size * 0.1)

    for i in range(n_folds):
        train_end = int(total_size * 0.6) + i * fold_size
        val_end = train_end + fold_size

        train = df.iloc[:train_end]
        val = df.iloc[train_end:val_end]

        yield i + 1, train, val


# ==========================================================
# XGBOOST FOLD
# ==========================================================
def train_xgboost_fold(train_df, val_df):

    train_fe = create_features(train_df.copy(), TARGET)
    val_fe = create_features(val_df.copy(), TARGET)

    X_train = train_fe.drop(columns=[TARGET])
    y_train = train_fe[TARGET]

    X_val = val_fe.drop(columns=[TARGET])
    y_val = val_fe[TARGET]

    model = get_xgboost_model()
    model.fit(X_train, y_train)

    preds = model.predict(X_val)
    rmse = np.sqrt(mean_squared_error(y_val, preds))

    return rmse


# ==========================================================
# LSTM FOLD
# ==========================================================
def train_lstm_fold(train_df, val_df,
                    window_size,
                    hidden_size,
                    num_layers,
                    dropout,
                    lr,
                    epochs=5):

    if num_layers == 1:
        dropout = 0.0

    train_df = create_features(train_df.copy(), TARGET)
    val_df = create_features(val_df.copy(), TARGET)

    X_train = train_df.drop(columns=[TARGET])
    y_train = train_df[TARGET]

    X_val = val_df.drop(columns=[TARGET])
    y_val = val_df[TARGET]

    train_dataset = TimeSeriesDataset(X_train, y_train, window_size)
    val_dataset = TimeSeriesDataset(X_val, y_val, window_size)

    train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

    model = LSTMModel(
        input_size=X_train.shape[1],
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout
    ).to(DEVICE)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            optimizer.zero_grad()
            loss = criterion(model(X_batch), y_batch)
            loss.backward()
            optimizer.step()

    model.eval()
    preds = []
    actuals = []

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            X_batch = X_batch.to(DEVICE)
            outputs = model(X_batch)

            outputs = outputs.view(-1)
            y_batch = y_batch.view(-1)

            preds.extend(outputs.cpu().numpy())
            actuals.extend(y_batch.cpu().numpy())

    preds = np.array(preds)
    actuals = np.array(actuals)

    rmse = np.sqrt(mean_squared_error(actuals, preds))

    return rmse


# ==========================================================
# OPTUNA OBJECTIVE
# ==========================================================
def objective(trial, df):

    window_size = trial.suggest_int("window_size", 24, 72)
    hidden_size = trial.suggest_categorical("hidden_size", [32, 64, 128])
    num_layers = trial.suggest_int("num_layers", 1, 3)
    dropout = trial.suggest_float("dropout", 0.1, 0.5)
    lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)

    rmses = []

    for fold, train_df, val_df in walk_forward_splits(df):
        logging.info(f"Starting walk-forward fold {fold}")
        rmse = train_lstm_fold(
            train_df, val_df,
            window_size, hidden_size,
            num_layers, dropout, lr
        )
        logging.info(f"Evaluating fold {fold} | LSTM_RMSE={rmse:.6f}")
        rmses.append(rmse)

    mean_rmse = np.mean(rmses)

    wandb.log({
        "trial_rmse": mean_rmse,
        "window_size": window_size,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "dropout": dropout,
        "lr": lr
    })

    return mean_rmse


# ==========================================================
# MAIN
# ==========================================================
def main():

    setup_logging()

    df = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    df_train = df[df["split"] == "train"].drop(columns=["split"])

    wandb.init(
        project="energy-forecasting",
        mode="offline",
        config={"device": str(DEVICE)}
    )

    print("\nRunning Optuna Tuning...\n")

    study = optuna.create_study(direction="minimize")
    study.optimize(lambda trial: objective(trial, df_train), n_trials=8)

    best_params = study.best_params
    wandb.log({"best_rmse": study.best_value})

    logging.info(f"Best Optuna Params: {best_params}")

    print("\nWalk-Forward with Best Parameters...\n")

    for fold, train_df, val_df in walk_forward_splits(df_train):

        logging.info(f"Starting walk-forward fold {fold}")
        print(f"\nStarting walk-forward fold {fold}")

        xgb_rmse = train_xgboost_fold(train_df, val_df)

        lstm_rmse = train_lstm_fold(
            train_df, val_df,
            best_params["window_size"],
            best_params["hidden_size"],
            best_params["num_layers"],
            best_params["dropout"],
            best_params["lr"],
            epochs=10
        )

        logging.info(
            f"Evaluating fold {fold} | "
            f"XGB_RMSE={xgb_rmse:.6f} | "
            f"LSTM_RMSE={lstm_rmse:.6f}"
        )

        wandb.log({
            f"fold_{fold}_xgb_rmse": xgb_rmse,
            f"fold_{fold}_lstm_rmse": lstm_rmse
        })

        print(f"Fold {fold} Results")
        print(f"XGB  RMSE: {xgb_rmse:.6f}")
        print(f"LSTM RMSE: {lstm_rmse:.6f}")

    wandb.finish()

    logging.info("===== TRAINING SESSION COMPLETED =====")
    print("Training Completed.")
    print(f"Logs saved to {LOG_FILE}")


if __name__ == "__main__":
    main()
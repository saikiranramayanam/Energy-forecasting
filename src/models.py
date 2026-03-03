# src/models.py

from xgboost import XGBRegressor

import torch
import torch.nn as nn
from torch.utils.data import Dataset


# ----------------------------
# 1️⃣ XGBoost Baseline Model
# ----------------------------
def get_xgboost_model():
    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    return model


# ----------------------------------
# 2️⃣ PyTorch Time Series Dataset
# ----------------------------------
class TimeSeriesDataset(Dataset):
    def __init__(self, X, y, window_size):
        """
        X: feature dataframe
        y: target series
        window_size: sequence length
        """
        self.X = X.values
        self.y = y.values
        self.window_size = window_size

    def __len__(self):
        return len(self.X) - self.window_size

    def __getitem__(self, idx):
        x_seq = self.X[idx:idx + self.window_size]
        y_target = self.y[idx + self.window_size]

        return (
            torch.tensor(x_seq, dtype=torch.float32),
            torch.tensor(y_target, dtype=torch.float32)
        )


# ----------------------------
# 3️⃣ LSTM Deep Learning Model
# ----------------------------
class LSTMModel(nn.Module):
    def __init__(self, input_size, hidden_size=64, num_layers=2, dropout=0.3):
        super(LSTMModel, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout
        )

        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        """
        x shape:
        (batch_size, window_size, input_size)
        """
        out, _ = self.lstm(x)

        # Take last time step
        out = out[:, -1, :]

        out = self.fc(out)

        return out.squeeze()
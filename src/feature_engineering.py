import pandas as pd


def add_calendar_features(df):
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["is_weekend"] = (df.index.dayofweek >= 5).astype(int)
    return df


def add_lag_features(df, target_col, lags=[1, 24, 168]):
    for lag in lags:
        df[f"{target_col}_lag_{lag}"] = df[target_col].shift(lag)
    return df


def add_rolling_features(df, target_col):
    df[f"{target_col}_rolling_mean_24"] = df[target_col].rolling(window=24).mean()
    df[f"{target_col}_rolling_std_24"] = df[target_col].rolling(window=24).std()
    return df


def create_features(df, target_col):
    df = add_calendar_features(df)
    df = add_lag_features(df, target_col)
    df = add_rolling_features(df, target_col)
    df = df.dropna()
    return df
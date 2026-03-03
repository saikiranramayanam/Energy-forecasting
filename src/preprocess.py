import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib   # ✅ NEW

RAW_PATH = "data/raw/household_power_consumption.txt"
PROCESSED_DIR = "data/processed"
PROCESSED_FILE = "data/processed/processed_data.csv"
SCALER_FILE = "data/processed/scaler.pkl"   # ✅ NEW


def load_data():
    print("Loading dataset...")

    df = pd.read_csv(
        RAW_PATH,
        sep=";",
        na_values="?",
        low_memory=False
    )

    print("Parsing datetime column...")

    df["datetime"] = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce"
    )

    df.drop(columns=["Date", "Time"], inplace=True)
    df.set_index("datetime", inplace=True)

    return df


def clean_data(df):
    print("Cleaning missing values...")
    df = df.dropna().copy()

    numeric_cols = df.columns
    df.loc[:, numeric_cols] = df.loc[:, numeric_cols].astype(float)

    return df


def resample_hourly(df):
    print("Resampling to hourly frequency...")
    df_hourly = df.resample("h").mean()
    df_hourly = df_hourly.dropna()
    return df_hourly


def train_test_split_time(df, test_size=0.2):
    print("Performing time-based split...")
    split_index = int(len(df) * (1 - test_size))
    train = df.iloc[:split_index]
    test = df.iloc[split_index:]
    return train, test


def scale_data(train, test):
    print("Scaling data (fit only on training)...")

    scaler = StandardScaler()

    train_scaled = scaler.fit_transform(train)
    test_scaled = scaler.transform(test)

    # ✅ SAVE SCALER (IMPORTANT FIX)
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    joblib.dump(scaler, SCALER_FILE)
    print(f"Scaler saved to {SCALER_FILE}")

    train_scaled = pd.DataFrame(
        train_scaled,
        index=train.index,
        columns=train.columns
    )

    test_scaled = pd.DataFrame(
        test_scaled,
        index=test.index,
        columns=test.columns
    )

    return train_scaled, test_scaled


def save_processed(train, test):
    print("Saving processed dataset...")

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    train["split"] = "train"
    test["split"] = "test"

    final_df = pd.concat([train, test])
    final_df.to_csv(PROCESSED_FILE)

    print(f"Saved to {PROCESSED_FILE}")


def main():
    df = load_data()
    df = clean_data(df)
    df = resample_hourly(df)

    print("Final shape after resampling:", df.shape)

    train, test = train_test_split_time(df)
    train_scaled, test_scaled = scale_data(train, test)

    save_processed(train_scaled, test_scaled)


if __name__ == "__main__":
    main()
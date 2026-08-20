"""
data_preprocessing.py
----------------------
Loads the raw historical dataset, cleans it, handles missing values
and outliers, and engineers features useful for regression /
time-series models (lag features, rolling averages, date parts).
"""

import numpy as np
import pandas as pd


def load_data(path="data/historical_data.csv"):
    df = pd.read_csv(path, parse_dates=["date"])
    df = df.sort_values("date").reset_index(drop=True)
    return df


def clean_data(df):
    df = df.copy()

    # Drop exact duplicate rows
    df = df.drop_duplicates()

    # Fill missing sales values via linear interpolation
    df["sales"] = df["sales"].interpolate(method="linear")
    df["sales"] = df["sales"].bfill().ffill()

    # Remove negative sales (data-entry errors)
    df = df[df["sales"] >= 0]

    # Cap extreme outliers using the IQR method
    q1, q3 = df["sales"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    df["sales"] = df["sales"].clip(lower=lower, upper=upper)

    df = df.reset_index(drop=True)
    return df


def engineer_features(df):
    df = df.copy()

    # Date-based features
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["day_of_year"] = df["date"].dt.dayofyear
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    # A simple numeric time index (used as the main regressor for trend)
    df["time_index"] = np.arange(len(df))

    # Lag features (previous day / previous week sales)
    df["lag_1"] = df["sales"].shift(1)
    df["lag_7"] = df["sales"].shift(7)

    # Rolling statistics (recent trend / volatility)
    df["rolling_mean_7"] = df["sales"].shift(1).rolling(window=7).mean()
    df["rolling_std_7"] = df["sales"].shift(1).rolling(window=7).std()

    # Drop rows with NaNs created by lag/rolling features
    df = df.dropna().reset_index(drop=True)
    return df


def preprocess(path="data/historical_data.csv"):
    df = load_data(path)
    df = clean_data(df)
    df = engineer_features(df)
    return df


if __name__ == "__main__":
    df = preprocess()
    print(f"Preprocessed dataset shape: {df.shape}")
    print(df.head())
    df.to_csv("data/processed_data.csv", index=False)
    print("Saved processed data -> data/processed_data.csv")

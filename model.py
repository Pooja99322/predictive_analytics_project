"""
model.py
---------
Trains two kinds of predictive models on the historical data:

1. Regression model (Random Forest Regressor) using engineered
   features (lags, rolling stats, date parts) to predict sales.
2. Time-series model (Holt-Winters Exponential Smoothing) that
   captures trend + seasonality directly from the sales series.

Both models are evaluated and compared in evaluate.py
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression


FEATURE_COLUMNS = [
    "time_index",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "is_weekend",
    "lag_1",
    "lag_7",
    "rolling_mean_7",
    "rolling_std_7",
]


def train_test_split_time(df, test_size=60):
    """Chronological split (never shuffle time-series data)."""
    train = df.iloc[:-test_size].reset_index(drop=True)
    test = df.iloc[-test_size:].reset_index(drop=True)
    return train, test


def train_regression_model(train_df, model_type="random_forest"):
    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["sales"]

    if model_type == "linear":
        model = LinearRegression()
    else:
        model = RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            random_state=42,
            n_jobs=-1,
        )

    model.fit(X_train, y_train)
    return model


def predict_regression(model, test_df):
    X_test = test_df[FEATURE_COLUMNS]
    return model.predict(X_test)


class HoltWintersModel:
    """
    A lightweight, dependency-free implementation of additive
    Holt-Winters triple exponential smoothing (level + trend +
    seasonality). Equivalent in spirit to
    statsmodels.tsa.holtwinters.ExponentialSmoothing(trend='add',
    seasonal='add'), implemented from scratch with numpy so the
    project has no extra dependency to install.
    """

    def __init__(self, season_length=7, alpha=0.3, beta=0.1, gamma=0.3):
        self.season_length = season_length
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.level = None
        self.trend = None
        self.seasonal = None

    def fit(self, series):
        series = np.asarray(series, dtype=float)
        L = self.season_length
        n = len(series)
        assert n >= 2 * L, "Need at least two full seasonal cycles to fit."

        # Initial level & trend from the average of the first two seasons
        season1_avg = series[:L].mean()
        season2_avg = series[L:2 * L].mean()
        level = season1_avg
        trend = (season2_avg - season1_avg) / L

        # Initial seasonal indices
        seasonal = [series[i] - season1_avg for i in range(L)]

        levels, trends = [level], [trend]
        seasonals = list(seasonal)

        for t in range(n):
            season_idx = t % L
            last_level = levels[-1]
            last_trend = trends[-1]
            last_seasonal = seasonals[t] if t < L else seasonals[t - L]

            obs = series[t]
            new_level = self.alpha * (obs - last_seasonal) + (1 - self.alpha) * (last_level + last_trend)
            new_trend = self.beta * (new_level - last_level) + (1 - self.beta) * last_trend
            new_seasonal = self.gamma * (obs - new_level) + (1 - self.gamma) * last_seasonal

            levels.append(new_level)
            trends.append(new_trend)
            seasonals.append(new_seasonal)

        self.level = levels[-1]
        self.trend = trends[-1]
        self.seasonal = seasonals[-L:]
        return self

    def forecast(self, steps):
        preds = []
        for h in range(1, steps + 1):
            season_idx = (h - 1) % self.season_length
            pred = self.level + h * self.trend + self.seasonal[season_idx]
            preds.append(max(pred, 0))
        return np.array(preds)


def train_timeseries_model(train_df, season_length=7):
    series = train_df["sales"].values
    model = HoltWintersModel(season_length=season_length)
    model.fit(series)
    return model


def predict_timeseries(model, steps):
    return model.forecast(steps)

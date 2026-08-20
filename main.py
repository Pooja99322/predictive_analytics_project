"""
main.py
--------
End-to-end pipeline for the "Predictive Analytics Using Historical Data"
project.

Steps:
 1. Generate/load historical data
 2. Clean & preprocess data, engineer features
 3. Train a regression model (Random Forest) AND a time-series model
    (Holt-Winters Exponential Smoothing)
 4. Evaluate both models (MAE, RMSE, R2, MAPE)
 5. Visualize actual vs predicted sales and save charts + a text report

Run with:
    python main.py
"""

import os
import pandas as pd

from src.generate_data import generate_historical_data
from src.data_preprocessing import clean_data, engineer_features
from src.model import (
    train_test_split_time,
    train_regression_model,
    predict_regression,
    train_timeseries_model,
    predict_timeseries,
)
from src.evaluate import evaluate_predictions, print_results
from src.visualize import plot_full_history, plot_predictions, plot_model_comparison


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # 1. Load or generate historical data
    data_path = "data/historical_data.csv"
    if not os.path.exists(data_path):
        print("No dataset found — generating synthetic historical data...")
        raw_df = generate_historical_data()
        raw_df.to_csv(data_path, index=False)
    else:
        raw_df = pd.read_csv(data_path, parse_dates=["date"])

    print(f"Loaded {len(raw_df)} rows of historical data.")

    # 2. Clean & engineer features
    clean_df = clean_data(raw_df)
    feat_df = engineer_features(clean_df)
    feat_df.to_csv("data/processed_data.csv", index=False)
    print(f"Processed dataset shape: {feat_df.shape}")

    plot_full_history(clean_df)

    # 3. Chronological train/test split
    train_df, test_df = train_test_split_time(feat_df, test_size=60)
    print(f"Train size: {len(train_df)} | Test size: {len(test_df)}")

    all_results = []

    # --- Regression model (Random Forest) ---
    rf_model = train_regression_model(train_df, model_type="random_forest")
    rf_preds = predict_regression(rf_model, test_df)
    rf_results = evaluate_predictions(test_df["sales"], rf_preds, "Random Forest Regression")
    print_results(rf_results)
    all_results.append(rf_results)
    plot_predictions(
        test_df["date"], test_df["sales"], rf_preds,
        "Random Forest", "outputs/random_forest_predictions.png"
    )

    # --- Time-series model (Holt-Winters) ---
    ts_model = train_timeseries_model(train_df[["date", "sales"]])
    ts_preds = predict_timeseries(ts_model, steps=len(test_df))
    ts_results = evaluate_predictions(test_df["sales"], ts_preds, "Holt-Winters Time Series")
    print_results(ts_results)
    all_results.append(ts_results)
    plot_predictions(
        test_df["date"], test_df["sales"], ts_preds,
        "Holt-Winters", "outputs/holt_winters_predictions.png"
    )

    # 4. Compare models
    plot_model_comparison(all_results)

    results_df = pd.DataFrame(all_results)
    results_df.to_csv("outputs/model_results.csv", index=False)

    print("\n=== Final Model Comparison ===")
    print(results_df.to_string(index=False))
    print("\nAll charts and results saved in the 'outputs/' folder.")


if __name__ == "__main__":
    main()

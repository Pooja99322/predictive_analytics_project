"""
evaluate.py
------------
Evaluates model predictions against actual values using standard
regression / forecasting accuracy metrics.
"""

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def evaluate_predictions(y_true, y_pred, model_name="Model"):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((np.array(y_true) - np.array(y_pred)) / np.array(y_true))) * 100

    results = {
        "model": model_name,
        "MAE": round(mae, 3),
        "RMSE": round(rmse, 3),
        "R2": round(r2, 4),
        "MAPE (%)": round(mape, 2),
    }
    return results


def print_results(results):
    print(f"\n--- {results['model']} Performance ---")
    print(f"MAE      : {results['MAE']}")
    print(f"RMSE     : {results['RMSE']}")
    print(f"R2 Score : {results['R2']}")
    print(f"MAPE     : {results['MAPE (%)']}%")

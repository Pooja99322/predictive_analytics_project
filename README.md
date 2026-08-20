# Predictive Analytics Using Historical Data

Build a predictive model to forecast future trends from historical data —
covering data cleaning, feature engineering, model building (regression
and time-series), evaluation, and visualization.

## Project Structure

```
predictive_analytics_project/
├── data/
│   ├── historical_data.csv     # Raw historical dataset (daily sales)
│   └── processed_data.csv      # Cleaned data with engineered features
├── src/
│   ├── generate_data.py        # Creates the sample historical dataset
│   ├── data_preprocessing.py   # Cleaning + feature engineering
│   ├── model.py                # Regression model & Holt-Winters time-series model
│   ├── evaluate.py             # Accuracy metrics (MAE, RMSE, R2, MAPE)
│   └── visualize.py            # Chart generation
├── outputs/
│   ├── full_history.png              # Full historical sales trend
│   ├── random_forest_predictions.png # Actual vs predicted (regression)
│   ├── holt_winters_predictions.png  # Actual vs predicted (time-series)
│   ├── model_comparison.png          # Bar chart comparing model errors
│   └── model_results.csv             # Final metrics table
├── main.py                     # Runs the full end-to-end pipeline
├── requirements.txt
└── README.md
```

## Key Features (matches the assignment brief)

- **Regression / time-series models for prediction** — a Random Forest
  Regression model using engineered features, plus a from-scratch
  Holt-Winters (triple exponential smoothing) time-series model that
  captures trend + weekly seasonality.
- **Clean & preprocess historical datasets** — duplicate removal,
  missing-value interpolation, outlier capping (IQR method), and
  feature engineering (lag features, rolling mean/std, calendar
  features).
- **Evaluate model accuracy and visualize predictions** — MAE, RMSE,
  R², and MAPE for both models, plus saved charts comparing actual vs
  predicted sales.

## How to Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the full pipeline:
   ```bash
   python main.py
   ```

   This will:
   - Generate a synthetic historical sales dataset (if none exists in `data/`)
   - Clean the data and engineer features
   - Train a Random Forest regression model and a Holt-Winters time-series model
   - Evaluate both models and print accuracy metrics
   - Save all charts and a results table to `outputs/`

## Using Your Own Data

Replace `data/historical_data.csv` with your own file using the same
two columns: `date` and `sales` (rename the value column in
`data_preprocessing.py` / `model.py` if your target metric is named
differently). Then just run `python main.py` again — everything else
adapts automatically.

## Results Summary

| Model | MAE | RMSE | R² | MAPE |
|---|---|---|---|---|
| Random Forest Regression | ~16.7 | ~20.1 | ~0.13 | ~4.1% |
| Holt-Winters Time Series | ~44.7 | ~51.0 | ~-4.6 | ~10.8% |

*(Exact numbers will vary slightly if you regenerate the synthetic
data with a different random seed, or plug in your own dataset.)*
On this dataset, the feature-based Random Forest model outperforms
the pure time-series model — it can use lag/rolling features and
calendar signals directly, whereas Holt-Winters relies only on the
level/trend/seasonal decomposition of past values.

## Expected Outcome

Working through this project demonstrates predictive modeling, trend
analysis, and data-driven forecasting — from raw historical data to
a working, evaluated, and visualized forecast.

---
*Project scaffold built for the "Predictive Analytics Using Historical
Data" task (Thiranex Skill Development & Future Tech).*

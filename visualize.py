"""
visualize.py
-------------
Generates visualizations comparing actual vs predicted sales,
saved to the outputs/ folder.
"""

import matplotlib.pyplot as plt


def plot_full_history(df, save_path="outputs/full_history.png"):
    plt.figure(figsize=(12, 5))
    plt.plot(df["date"], df["sales"], color="#2E5EAA", linewidth=1)
    plt.title("Historical Sales Data")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_predictions(dates, y_true, y_pred, model_name, save_path):
    plt.figure(figsize=(12, 5))
    plt.plot(dates, y_true, label="Actual", color="#222222", linewidth=1.8)
    plt.plot(dates, y_pred, label=f"Predicted ({model_name})",
              color="#E4572E", linewidth=1.8, linestyle="--")
    plt.title(f"Actual vs Predicted Sales — {model_name}")
    plt.xlabel("Date")
    plt.ylabel("Sales")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_model_comparison(results_list, save_path="outputs/model_comparison.png"):
    models = [r["model"] for r in results_list]
    rmse = [r["RMSE"] for r in results_list]
    mae = [r["MAE"] for r in results_list]

    x = range(len(models))
    width = 0.35

    plt.figure(figsize=(8, 5))
    plt.bar([i - width / 2 for i in x], rmse, width, label="RMSE", color="#2E5EAA")
    plt.bar([i + width / 2 for i in x], mae, width, label="MAE", color="#E4572E")
    plt.xticks(list(x), models)
    plt.ylabel("Error")
    plt.title("Model Accuracy Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
import os
from xgb import AttackedJetDataset
import shap
from feature_names_sim import all_feature_names
import pandas as pd
import time
import joblib  # for saving/loading large objects

import matplotlib
matplotlib.use('Agg')

# -------- Utility: Scatter Plot -------- #
def plot_scatter_true_vs_pred(true_vals, pred_vals, save_path=None):
    plt.figure(figsize=(6, 6))
    plt.scatter(true_vals, pred_vals, alpha=0.3, s=10, edgecolors="none")
    plt.plot([0, 1], [0, 1], color='red', linestyle='--', label='Ideal')
    plt.xlabel("True Magnitude")
    plt.ylabel("Predicted Magnitude")
    plt.title("True vs Predicted Magnitude")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Scatter plot saved to {save_path}")

# -------- Utility: Binned Heatmap -------- #
def plot_binned_prediction_heatmap(true_vals, pred_vals, class_values, save_path=None):
    bin_edges = np.concatenate([
        [class_values[0] - 0.0625],
        (class_values[:-1] + class_values[1:]) / 2,
        [class_values[-1] + 0.0625]
    ])
    true_bins = np.digitize(true_vals, bin_edges) - 1
    pred_bins = np.digitize(pred_vals, bin_edges) - 1

    n_bins = len(class_values)
    matrix = np.zeros((n_bins, n_bins), dtype=int)
    for t, p in zip(true_bins, pred_bins):
        if 0 <= t < n_bins and 0 <= p < n_bins:
            matrix[t, p] += 1

    row_sums = matrix.sum(axis=1, keepdims=True)
    matrix_norm = matrix / np.where(row_sums == 0, 1, row_sums)

    plt.figure(figsize=(9, 7))
    sns.heatmap(
        matrix_norm,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=class_values,
        yticklabels=class_values,
        cbar=True,
        cbar_kws={"label": "Fraction"}
    )
    plt.xlabel("Predicted Magnitude")
    plt.ylabel("True Magnitude")
    plt.title("Binned Prediction Heatmap")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Binned heatmap saved to {save_path}")

def compute_shap_values(model, background, samples, save_path=None):
    start_time = time.time()
    explainer = shap.TreeExplainer(model, data=background, feature_perturbation="interventional")
    shap_values = explainer.shap_values(samples)
    elapsed = time.time() - start_time

    print(f"SHAP values computed in {elapsed:.2f} seconds for {len(samples)} samples.")

    if save_path:
        joblib.dump((explainer.expected_value, shap_values), save_path)
        print(f"Saved SHAP values to {save_path}")

    return explainer.expected_value, shap_values

def plot_shap(explainer_value, shap_values, data, idx=0, plot_type="waterfall", save_path=None, **kwargs):
    x_row = data.iloc[idx]
    shap_row = shap_values[idx]

    if plot_type == "waterfall":
        shap.plots.waterfall(shap.Explanation(
            values=shap_row,
            base_values=explainer_value,
            data=x_row,
            feature_names=data.columns,
        ))
    elif plot_type == "beeswarm":
        shap.plots.beeswarm(shap.Explanation(
            values=shap_values,
            base_values=explainer_value,
            data=data,
            feature_names=data.columns,
        ))
    else:
        raise ValueError(f"Unsupported plot type: {plot_type}")

    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
        print(f"SHAP {plot_type} plot saved to {save_path}")
    plt.close()

if __name__ == "__main__":

    # -------- Configuration -------- #
    output_dir = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/output/xgb/all626_large5_restrict_reg/"
    data_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/large_5_restrict_20files/"
    test_folder = data_root + "test_shuffled"
    model_path = os.path.join(output_dir, "xgb_regressor.json")

    # -------- Load data -------- #
    x_test, y_test = AttackedJetDataset(test_folder)

    # -------- Load model -------- #
    model = xgb.Booster()
    model.load_model(model_path)
    dtest = xgb.DMatrix(x_test)

    # -------- Predict -------- #
    y_pred = model.predict(dtest)

    # -------- Metrics -------- #
    mse = np.mean((y_pred - y_test) ** 2)
    mae = np.mean(np.abs(y_pred - y_test))
    print(f"Testing MSE Loss: {mse:.4f}")
    print(f"Testing MAE:      {mae:.4f}")

    # -------- Plots -------- #
    # plot_scatter_true_vs_pred(y_test, y_pred, save_path=os.path.join(output_dir, "scatter_true_vs_pred.png"))

    # class_values = np.array([0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0])
    # plot_binned_prediction_heatmap(y_test, y_pred, class_values,
    #                                save_path=os.path.join(output_dir, "binned_heatmap.png"))

    # Input preparation
    background = x_test[:50000]
    samples = pd.DataFrame(x_test[:10000], columns=all_feature_names)
    print("labels: ", y_test[:20])
    print("preds: ", y_pred[:20])

    # Compute and save SHAP values
    explainer_val, shap_vals = compute_shap_values(model, background, samples, save_path=output_dir+"shap_values.joblib")

    # Or load previously computed values
    # explainer_val, shap_vals = joblib.load("shap_values.joblib")

    # Waterfall plot
    plot_shap(explainer_val, shap_vals, x_input_df, idx=0, plot_type="waterfall", save_path=output_dir+"waterfall.png")

    # Beeswarm plot
    plot_shap(explainer_val, shap_vals, x_input_df, plot_type="beeswarm", save_path=output_dir+"beeswarm.png")
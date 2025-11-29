import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from dnn_regressor import SimpleJetRegressor, AttackedJetRegressionDataset 
from xgb import AttackedJetDataset
import os
import matplotlib
import seaborn as sns
import shap
import time
import joblib
from feature_names_sim import all_feature_names
import pandas as pd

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

# -------- Utility: Learning Curve -------- #
def plot_learning_curve(metrics_path, save_path=None):
    metrics = np.load(metrics_path)
    train_losses = metrics["train_losses"]
    val_losses = metrics["val_losses"]
    epochs = np.arange(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title("Learning Curve")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Learning curve saved to {save_path}")

# -------- Utility: Binned Heatmap -------- #
def plot_binned_prediction_heatmap(true_vals, pred_vals, class_values, save_path=None):
    """
    Plots a 2D histogram showing the density of predicted vs. true values
    using predefined discrete class bins.
    """
    # Bin edges
    bin_edges = np.concatenate([
        [class_values[0] - 0.0625],
        (class_values[:-1] + class_values[1:]) / 2,
        [class_values[-1] + 0.0625]
    ])
    print(bin_edges)

    # Bin true and predicted values
    true_bins = np.digitize(true_vals, bin_edges) - 1
    pred_bins = np.digitize(pred_vals, bin_edges) - 1

    n_bins = len(class_values)
    matrix = np.zeros((n_bins, n_bins), dtype=int)

    for t, p in zip(true_bins, pred_bins):
        if 0 <= t < n_bins and 0 <= p < n_bins:
            matrix[t, p] += 1

    # Normalize rows
    row_sums = matrix.sum(axis=1, keepdims=True)
    matrix_norm = matrix / np.where(row_sums == 0, 1, row_sums)

    # Plot with seaborn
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

# -------- Utility: SHAP -------- #
def compute_shap_values_dnn(model, background, sample, device, save_path=None):
    model.eval()

    # Define prediction function that takes numpy and returns numpy
    def predict_fn(x):
        x_tensor = torch.tensor(x, dtype=torch.float32).to(device)
        with torch.no_grad():
            preds = model(x_tensor).cpu().numpy()
        return preds

    # Create explainer
    start = time.time()
    explainer = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(sample).squeeze(-1)
    elapsed = time.time() - start

    print(f"SHAP values computed in {elapsed:.2f} seconds for {sample.shape[0]} samples.")

    # Manually compute expected value
    expected_value = predict_fn(background).mean()

    if save_path:
        joblib.dump((expected_value, shap_values), save_path)
        print(f"Saved SHAP values to {save_path}")
    return expected_value, shap_values

def plot_shap_dnn(explainer_value, shap_values, data, idx=0, plot_type="waterfall", save_path=None, **kwargs):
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
    data_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/large_5_restrict_20files/"
    test_folder = data_root + "test_shuffled"
    output_dir = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/output/dnn/a626_large5_restrict_20files_reg/"
    best_model_path = output_dir + "best_regressor.pth"
    stats_path = os.path.join(data_root + "train_shuffled", "stat/feature_stats.npz")
    metrics_path = os.path.join(output_dir, "regression_metrics.npz")

    batch_size = 512
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------- Load Feature Stats -------- #
    stats = np.load(stats_path)
    means, stds = stats["means"], stats["stds"]

    # -------- Load Dataset -------- #
    test_dataset = AttackedJetRegressionDataset(test_folder, means=means, stds=stds)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # -------- Load Model -------- #
    model = SimpleJetRegressor().to(device)
    checkpoint = torch.load(best_model_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # -------- Evaluate -------- #
    true_vals = []
    pred_vals = []
    all_inputs = []
    criterion = torch.nn.MSELoss()
    num_batches = 0

    with torch.no_grad():
        for data, targets in test_loader:
            inputs = data.to(device)
            targets = targets.to(device).float().squeeze(1)
            outputs = model(inputs).squeeze(1)
            true_vals.append(targets.cpu().numpy())
            pred_vals.append(outputs.cpu().numpy())
            all_inputs.append(data.cpu().numpy())

    true_vals = np.concatenate(true_vals)
    pred_vals = np.concatenate(pred_vals)

    mse = np.mean((pred_vals - true_vals) ** 2)
    mae = np.mean(np.abs(pred_vals - true_vals))
    print(f"Testing MSE Loss: {mse:.4f}")
    print(f"Testing MAE:  {mae:.4f}")

    # -------- Plots -------- #
    # plot_scatter_true_vs_pred(true_vals, pred_vals, save_path=os.path.join(output_dir, "scatter_true_vs_pred.png"))
    # plot_learning_curve(metrics_path, save_path=os.path.join(output_dir, "regression_curve.png"))
    class_values = np.array([0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0])
    # plot_binned_prediction_heatmap(true_vals, pred_vals, class_values,
    #                                save_path=os.path.join(output_dir, "binned_heatmap.png"))

    # -------- SHAP -------- #
    use_saved_shap = False  # ← Set to False to recompute

    X = np.concatenate(all_inputs, axis=0)  # ← used later for SHAP
    background = X[:4000]          # use part of test set as background
    sample = X[:20]
    print("Background tensor shape:", background.shape)
    # -------- Load unnormalized data -------- #
    sample_to_explain_un, _ = AttackedJetDataset(test_folder)
    x_input_df = pd.DataFrame(sample_to_explain_un[:20], columns=all_feature_names)

    shap_path = os.path.join(output_dir, "shap_dnn.joblib")

    if use_saved_shap and os.path.exists(shap_path):
        print(f"Loading SHAP values from {shap_path}")
        expected_val, shap_vals = joblib.load(shap_path)
    else:
        expected_val, shap_vals = compute_shap_values_dnn(
            model,
            background=background,
            sample=sample,
            device=device,
            save_path=shap_path
        )

    # Additivity diagnostic
    with torch.no_grad():
        model_preds = model(sample_to_explain.to(device)).cpu().numpy().squeeze()

    # print("labels: ", true_vals[:20])
    # print("preds: ", pred_vals[:20])
    phi_sums = np.sum(shap_vals, axis=1).squeeze()
    diff = np.abs(phi_sums + expected_val - model_preds)
    # print("exp val: ", expected_val)
    # print("shap_sums: ", phi_sums)
    # print("model_pred: ", model_preds)
    # print("diff: ", diff)
    print(f"[SHAP Additivity Diagnostic] Max diff: {np.max(diff):.6f}, Mean diff: {np.mean(diff):.6f}")

    # Plot options
    print("shap value: ", shap_vals.shape)
    plot_shap_dnn(expected_val, shap_vals, x_input_df, plot_type="waterfall",
                  idx=0,
                  save_path=os.path.join(output_dir, "shap_waterfall.png"))

    plot_shap_dnn(expected_val, shap_vals, x_input_df, plot_type="beeswarm",
                  save_path=os.path.join(output_dir, "shap_beeswarm.png"))


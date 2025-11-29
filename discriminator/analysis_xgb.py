import numpy as np
import os
import xgboost as xgb
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
from feature_names_sim import all_feature_names 
from analysis_xgb_regressor import compute_shap_values, plot_shap
from xgb import AttackedJetDataset 
from collections import defaultdict
from matplotlib.colors import to_rgba
import glob
import joblib
import shap
import time
import mplhep as hep  # CMS/HEP style

matplotlib.use('Agg')
plt.style.use(hep.style.CMS)

def plot_training_curve(output_dir):

    data = np.load(output_dir + "training_metric.npz")

    train_loss = data["train_mlogloss"]
    val_loss   = data["val_mlogloss"]
    train_acc  = 1 - data["train_merror"]
    val_acc    = 1 - data["val_merror"]

    epochs = len(train_loss)
    x_axis = range(epochs)

    # ---- Font settings ----
    fontsize_labels = 14
    fontsize_ticks  = 12
    fontsize_legend = 12
    fontsize_cms    = 16
    fontsize_title  = 14
    # -----------------------

    plt.style.use(hep.style.CMS)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # --- Loss subplot ---
    axes[0].plot(x_axis, train_loss, label="Train Loss")
    axes[0].plot(x_axis, val_loss, label="Validation Loss")
    axes[0].set_xlabel("Boosting Rounds", fontsize=fontsize_labels)
    axes[0].set_ylabel("Log Loss", fontsize=fontsize_labels)
    axes[0].tick_params(axis="both", labelsize=fontsize_ticks)
    axes[0].legend(fontsize=fontsize_legend)
    # axes[0].set_title("XGBoost Learning Curve (Loss)", fontsize=fontsize_title)

    # Grids
    axes[0].grid(which="major", linestyle="-", linewidth=0.5, alpha=0.7)
    axes[0].grid(which="minor", linestyle=":", linewidth=0.4, alpha=0.5)
    axes[0].minorticks_on()

    hep.cms.label(ax=axes[0], data=False, label="Private Work", loc=0, fontsize=fontsize_cms)

    # --- Accuracy subplot ---
    axes[1].plot(x_axis, train_acc, label="Train Accuracy")
    axes[1].plot(x_axis, val_acc, label="Validation Accuracy")
    axes[1].set_xlabel("Boosting Rounds", fontsize=fontsize_labels)
    axes[1].set_ylabel("Accuracy", fontsize=fontsize_labels)
    axes[1].tick_params(axis="both", labelsize=fontsize_ticks)
    axes[1].legend(fontsize=fontsize_legend)
    # axes[1].set_title("XGBoost Learning Curve (Accuracy)", fontsize=fontsize_title)

    # Grids
    axes[1].grid(which="major", linestyle="-", linewidth=0.5, alpha=0.7)
    axes[1].grid(which="minor", linestyle=":", linewidth=0.4, alpha=0.5)
    axes[1].minorticks_on()

    hep.cms.label(ax=axes[1], data=False, label="Private Work", loc=0, fontsize=fontsize_cms)

    plt.tight_layout()
    plt.savefig(output_dir + "training_curve.png", dpi=300)
    plt.close(fig)


def plot_confusion_matrix(y_test_int, y_pred, output_dir):
    # --- Metrics ---
    accuracy = accuracy_score(y_test_int, y_pred)
    print(f"Test Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(classification_report(y_test_int, y_pred, digits=4))

    # --- Confusion matrix (row-normalized) ---
    cm = confusion_matrix(y_test_int, y_pred, normalize='true')

    # --- Font & style settings ---
    fontsize_labels   = 14
    fontsize_ticks    = 13
    fontsize_annot    = 14
    fontsize_cbar_lab = 12
    fontsize_cbar_tick= 10
    fontsize_cms      = 16

    plt.style.use(hep.style.CMS)

    fig, ax = plt.subplots(figsize=(8.5, 6.5), constrained_layout=True)

    # ---- Mask upper triangle ----
    mask = np.triu(np.ones_like(cm, dtype=bool), k=1)

    # Draw heatmap
    hm = sns.heatmap(
        cm,
        # mask=mask,   # <--- hide upper triangle
        annot=True,
        fmt=".2f",
        cmap="Blues",
        xticklabels=[f"{v:.3f}" for v in class_values],
        yticklabels=[f"{v:.3f}" for v in class_values],
        square=True,
        ax=ax
    )

    # Axis labels
    ax.set_xlabel("Predicted Attack Magnitude", fontsize=fontsize_labels)
    ax.xaxis.set_label_coords(0.68, -0.05)
    ax.set_ylabel("True Attack Magnitude", fontsize=fontsize_labels)
    ax.yaxis.set_label_coords(-0.1, 0.68)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=fontsize_ticks)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=fontsize_ticks)

    # Ticks
    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", length=4, width=0.8, top=False, right=False)

    # Annotation font size
    for text in hm.texts:
        text.set_fontsize(fontsize_annot)

    # Colorbar
    cbar = ax.collections[0].colorbar
    cbar.set_label("Proportion", rotation=270, labelpad=12,
                   fontsize=fontsize_cbar_lab, va="center")
    cbar.ax.tick_params(labelsize=fontsize_cbar_tick)
    cbar.ax.yaxis.set_label_coords(2.5, 0.4)

    # CMS label
    hep.cms.label(ax=ax, data=False, label="Private Work", loc=0, fontsize=fontsize_cms, com=13.6)

    # Save
    out_path = output_dir + "confusion_matrix.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print("confusion matrix saved:", out_path)

def original_distribution_by_class(bins, hist_range, jet_classes, x_test_feature):

    # Colors for jet classes (matching the reference plot: blue, green, red)
    jet_colors = {0: "blue", 1: "green", 2: "red"}
    labels = {0: "(b, bb, b_lep) jets", 1: "c jets", 2: "(uds, g) jets"}

    # Create the figure
    plt.figure(figsize=(8, 8))

    # Plot histograms for each jet class with log scale
    for jet_class in [0, 1, 2]:

        if jet_class == 0:
            mask = jet_classes < 3
        elif jet_class == 1:
            mask = jet_classes == 3
        elif jet_class == 2:
            mask = jet_classes > 3

        plt.hist(x_test_feature[mask], bins=bins, range=hist_range, histtype="step", 
                 color=jet_colors[jet_class], label=labels[jet_class], density=True, linewidth=1)

    plt.xlabel("2D SIP [cm] (above charm)")
    plt.ylabel("N (normalized)")
    plt.yscale("log")
    plt.legend()
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.title("Jet Class Distribution in Attacked Dataset")
    plt.savefig(output_dir+"hist_f0_original.png", dpi=300)

def _js_distance_from_hist(p_counts, q_counts, eps=1e-12):
    """
    Compute Jensen–Shannon distance from two discrete distributions.
    Inputs are normalized probabilities (sum=1). Returns distance in [0, 1].
    """
    # Ensure proper probabilities and numerical stability
    P = np.clip(p_counts, eps, None)
    Q = np.clip(q_counts, eps, None)
    P = P / P.sum()
    Q = Q / Q.sum()
    M = 0.5 * (P + Q)

    # KL(P||M) and KL(Q||M)
    kl_pm = np.sum(P * np.log(P / M))
    kl_qm = np.sum(Q * np.log(Q / M))
    js_div = 0.5 * (kl_pm + kl_qm)          # Jensen–Shannon divergence
    js_dist = np.sqrt(js_div)               # Jensen–Shannon distance
    return js_dist

def original_distribution_by_magnitude(
    bins, hist_range, attack_magnitudes, x_test_feature, output_dir,
    xlabel=r'TagVarCSV_trackSip2dValAboveCharm',
):
    print("Plotting distribution by magnitude.")

    attack_color = {
        0: "#d62728",  # red      
        1: "#ff7f0e",  # orange
        2: "#17becf",  # cyan
        3: "#9467bd",  # purple
        4: "#1f77b4",  # muted blue
        5: "#8c564b",  # brown
        6: "#e377c2",  # pink
        7: "#7f7f7f",  # gray
        8: "#2ca02c",  # green
    }

    fig, ax = plt.subplots(figsize=(8, 8))

    # Plot histograms for selected magnitudes
    for attack in [0, 4, 8]:
        attack_mask = attack_magnitudes == attack
        if np.any(attack_mask):
            ax.hist(
                x_test_feature[attack_mask],
                bins=bins,
                range=hist_range,
                histtype="step",
                color=attack_color[attack],
                linestyle="solid",
                label=f"($ε_g$={attack*0.125:.3f})",
                linewidth=1,
                density=True
            )

    # ---------- JSD computation ----------
    # Build normalized histograms for each class 0..8 using the SAME bins/range
    hist_probs = {}
    bin_edges = None
    for cls in range(9):
        mask = (attack_magnitudes == cls)
        if np.any(mask):
            counts, bin_edges = np.histogram(
                x_test_feature[mask], bins=bins, range=hist_range, density=True
            )
            # Convert density to discrete probs: multiply by bin width and renormalize (safer)
            bin_widths = np.diff(bin_edges)
            probs = counts * bin_widths
            probs = probs / probs.sum() if probs.sum() > 0 else np.ones_like(probs) / len(probs)
        else:
            # If no samples for this class, use uniform tiny probs to avoid NaNs
            probs = np.ones(bins) / bins
        hist_probs[cls] = probs

    # Reference = class 0
    ref = hist_probs[0]
    jsd_results = {}
    for cls in range(1, 9):
        jsd = _js_distance_from_hist(ref, hist_probs[cls])
        jsd_results[cls] = jsd

    # Print results nicely
    print("Jensen–Shannon distance to nominal (class 0):")
    for cls, val in jsd_results.items():
        print(f"  JSD(0, {cls})  ε={cls*0.125:.3f} : {val:.7f}")

    # Axis labels and limits
    ax.set_xlabel(xlabel, fontsize=18)
    ax.set_ylabel("N (normalized)", fontsize=18)
    ax.set_xlim(hist_range)
    ax.set_yscale("log")

    # Ticks
    ax.minorticks_on()
    ax.tick_params(axis="both", which="major", labelsize=18)
    ax.tick_params(axis="x", which="minor", length=4, color="gray", labelsize=14)

    # Grid
    ax.grid(True, which="both", linestyle="--", linewidth=0.5)
    ax.grid(True, which="minor", linestyle=":", linewidth=0.3)

    # Legend
    ax.legend(fontsize=14)

    # CMS label
    hep.cms.label(
        ax=ax,
        data=False,
        label="Private Work",   # → shows "CMS Private Work"
        loc=0,                  # upper left
        fontsize=18,
        com=13.6
    )

    plt.tight_layout()
    out_path = output_dir + xlabel + ".png"
    plt.savefig(out_path, dpi=300)
    print(f"Saved plot to {out_path}")


def original_distribution_by_class_magnitude(bins, hist_range, jet_classes, attack_magnitudes,x_test_feature):

    jet_colors = {0: "blue", 1: "green", 2: "red"}
    labels = {0: "(b, bb, b_lep) jets", 1: "c jets", 2: "(uds, g) jets"}

    attack_shades = {
        0: 1.0,   # Full color for nominal (ε=0)
        4: 0.7, # Slightly faded for ε=0.1
        8: 0.4  # More faded for ε=0.2
    }

    # Define jet class masks efficiently
    jet_class_masks = {
        0: jet_classes < 3,   # b-jets
        1: jet_classes == 3,   # c-jets
        2: jet_classes > 3     # uds-jets
    }

    plt.figure(figsize=(8, 8))

    # Plot histograms for each jet class and attack magnitude
    for jet_class, mask in jet_class_masks.items():
        base_color = to_rgba(jet_colors[jet_class])  # Get base color as RGBA
        for attack in [0,4, 8]:
            attack_mask = mask & (attack_magnitudes == attack)  # Apply both jet class and attack conditions
            if np.any(attack_mask):  # Ensure there are samples for this class & attack magnitude
                adjusted_color = base_color[:3] + (attack_shades[attack],)  # Adjust alpha for transparency
                plt.hist(x_test_feature[attack_mask], bins=bins, range=hist_range, histtype="step",
                         color=adjusted_color, linestyle="solid", 
                         label=f"{labels[jet_class]} (ε={attack*0.025})", linewidth=1, density=True)

    plt.xlabel("PUPPI weight (NPF 1)")
    plt.xlim(hist_range)
    plt.ylabel("N (normalized)")
    plt.yscale("log")
    plt.title(f"Distribution of Different Attack Magnitude")
    plt.grid(True, which="both", linestyle="--", linewidth=0.5)
    plt.legend()

    plt.savefig(output_dir + f"hist_f0_mag_original.png", dpi=300)


def distribution_by_class_predicion(bins, hist_range, jet_classes, x_test_feature, compare):

    # Colors for jet classes (matching the reference plot: blue, green, red)
    jet_colors = {0: "blue", 1: "green", 2: "red"}
    labels = {0: "(b, bb, b_lep) jets", 1: "c jets", 2: "(uds, g) jets"}

    # Define jet class masks efficiently
    jet_class_masks = {
        0: jet_classes < 3,   # b-jets
        1: jet_classes == 3,   # c-jets
        2: jet_classes > 3     # uds-jets
    }

    # Iterate through each jet class
    for jet_class, mask in jet_class_masks.items():
        
        # Get indices for the current jet class
        mask_indices = np.where(mask)[0]
        correct_indices = mask_indices[compare[mask_indices]]  
        incorrect_indices = mask_indices[~compare[mask_indices]] 

        # Create and plot histograms
        plt.figure(figsize=(8, 8))
        sns.histplot(x_test_feature[correct_indices], color="green", label="Correct Predictions", 
                     bins=bins, binrange=hist_range, stat="density")
        sns.histplot(x_test_feature[incorrect_indices], color="red", label="Incorrect Predictions", 
                     bins=bins, binrange=hist_range, stat="density")

        # Formatting
        plt.xlabel("2D SIP [cm] (above charm)")
        plt.xlim(hist_range)
        plt.ylabel("N (normalized)")
        plt.yscale("log")
        plt.title(f"{labels[jet_class]} Distribution for Correct and Incorrect Predictions")
        plt.grid(True, which="both", linestyle="--", linewidth=0.5)
        plt.legend()

        # Save the figure
        plt.savefig(output_dir + f"hist_f0_jet{jet_class}_30.png", dpi=300)

def distribution_by_prediction(bins, hist_range, feature_correct, feature_incorrect):

    # Plot histograms
    plt.figure(figsize=(8, 8))
    sns.histplot(feature_correct, color="green", label="Correct Predictions", bins=bins, binrange=hist_range, stat="density")
    sns.histplot(feature_incorrect, color="red", label="Incorrect Predictions", bins=bins, binrange=hist_range, stat="density")

    plt.xlabel("2D SIP [cm] (above charm)")
    plt.xlim(hist_range)
    plt.ylabel("N(normalized)")
    plt.yscale("log")
    plt.title("Distribution for Correct and Incorrect Predictions")
    plt.legend()
    plt.savefig(output_dir+"hist_f0_30.png", dpi=300)


def accuracy_by_class(jet_classes, y_test_int, y_pred_int):

    class_accuracy = defaultdict(lambda: {"correct": 0, "total": 0})

    for jet_class, true_label, pred_label in zip(jet_classes, y_test_int, y_pred_int):
        class_accuracy[jet_class]["total"] += 1
        if true_label == pred_label:
            class_accuracy[jet_class]["correct"] += 1

    # Compute accuracy per jet class
    jet_class_names = ["b", "bb", "lepB", "c", "uds", "g"]
    for i in range(6):
        correct = class_accuracy[i]["correct"]
        total = class_accuracy[i]["total"]
        print(f"Class {jet_class_names[i]} : Accuracy = {correct/total:.3f} ({correct}/{total})")

    accuracies = [class_accuracy[i]["correct"] / class_accuracy[i]["total"] if class_accuracy[i]["total"] > 0 else 0 for i in range(6)]

    # Extracting values for plotting
    total_samples = [class_accuracy[i]["total"] for i in range(6)]
    correct_predictions = [class_accuracy[i]["correct"] for i in range(6)]
    incorrect_predictions = np.array(total_samples) - np.array(correct_predictions)

    # Plot stacked bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(jet_class_names, correct_predictions, label="Correct Predictions", color="blue")
    ax.barh(jet_class_names, incorrect_predictions, left=correct_predictions, label="Incorrect Predictions", color="orange")

    # Add accuracy text on each bar
    for i in range(6):
        ax.text(total_samples[i] + 2, i, f"{accuracies[i]:.2%}", va='center', fontsize=10)

    # Labels and title
    ax.set_ylabel("Jet Class")
    ax.set_xlabel("Number of Jets")
    ax.set_title("Prediction Performance by Jet Class")
    ax.legend()

    plt.savefig(output_dir+"class_acc_30.png", dpi=300)

if __name__ == "__main__":

    # -------- Configuration -------- #
    # Define paths
    output_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/output/xgb/"
    output_dir = output_root+"all626_large5_restrict/"
    # plot_data_dir = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/output/plot_dataset/OOBcutset/"
    # plot_data_dir = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/output/plot_dataset/tree_artifact/"
    plot_data_dir = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/output/plot_dataset/fullset/"
    os.makedirs(plot_data_dir, exist_ok=True)
    model_path = output_dir+"xgb_model.json"

    data_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/"
    # test_folder = data_root+"large_5_restrict_20files/test_shuffled"
    test_folder = data_root+"large_5_restrict_20files/_OOB_test" # for OOB

    output_dir = output_dir + "_OOBtest/"

    # -------- Load Data -------- #
    # Load the test dataset
    x_test, y_test = AttackedJetDataset(test_folder)
    print("test data shape: ", x_test.shape) # (n, 626)
        
    # Map floating labels to integers (same as during training)
    class_values = np.array([0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1])
    y_test_int = np.searchsorted(class_values, y_test)

    dtest = xgb.DMatrix(x_test)

    # -------- Load Model -------- #
    # Load the trained model
    model = xgb.Booster()
    model.load_model(model_path)
    print(f"Model loaded.") 

    # predict
    y_pred = model.predict(dtest) 
    # y_pred_floats = class_values[y_pred.astype(int)]

    # Identify correctly and incorrectly classified samples
    # compare = y_pred == y_test_int
    # correct_indices = np.where(y_pred == y_test_int)[0]
    # incorrect_indices = np.where(y_pred != y_test_int)[0]

    # print(f"Correctly classified samples: {len(correct_indices)}")
    # print(f"Incorrectly classified samples: {len(incorrect_indices)}")

    feature_index = 20
    # feature_values = x_test[:, feature_index]
    # print(f"Min: {feature_values.min()}, Max: {feature_values.max()}")
    # print(np.unique(feature_values))
    # print(f"Mean: {feature_values.mean()}, Std: {feature_values.std()}")

    # feature_correct = x_test[correct_indices, feature_index]
    # feature_incorrect = x_test[incorrect_indices, feature_index]

    # jet_classes = x_test[:, 15].astype(int)
    # print(np.max(x_test[:, feature_index]))

    hist_range = (-1.2, 1.2)
    bins = 120

    # plot_training_curve(output_dir)
    plot_confusion_matrix(y_test_int, y_pred, output_dir)
    # original_distribution_by_class(bins, hist_range, jet_classes, x_test_30[:, feature_index])
    # distribution_by_class_predicion(bins, hist_range, jet_classes, x_test_30[:, feature_index], compare)
    # original_distribution_by_class_magnitude(bins, hist_range, jet_classes, y_test_int, x_test[:, feature_index])
    # original_distribution_by_magnitude(bins, hist_range, y_test_int, x_test[:, feature_index], plot_data_dir, r"$\frac{\vec{p}_{\text{track}} \cdot \hat{p}_{\text{jet}}}{|\vec{p}_{\text{track}}|}$ (CPF 1)")
    # distribution_by_prediction(bins, hist_range, feature_correct, feature_incorrect)
    # accuracy_by_class(jet_classes, y_test_int, y_pred)


    

    # background = x_test[:50000]
    # samples = x_test[60000:70000]
    # samples = pd.DataFrame(x_test[:10000], columns=all_feature_names)
    # x_input_df = pd.DataFrame(x_test[30000:40000], columns=all_feature_names)

    # -------- Compute SHAP values -------- #
    # explainer_val, shap_vals = compute_shap_values(model, background, samples, save_path=output_dir + "_OOBtest/shap_xgb_classifier_6.joblib")
    # explainer_val, shap_vals = joblib.load(output_dir + "shap_xgb_classifier_0.joblib")

    # -------- Example Output -------- #
    # print("Labels: ", y_test_int[:20])
    # print("Predictions: ", y_pred[:20])
    # print("shap shape: ",shap_vals.shape)
    # print("explainer_val: ",explainer_val)

    # labels_dump_path = os.path.join(output_dir, "labels_with_preds.joblib")

    # joblib.dump({
    #     "true_labels": y_test_int,
    #     "pred_classes": y_pred
    # }, labels_dump_path)

    # # -------- Plot SHAP -------- #
    # class_idx = 0
    # plot_shap(explainer_val[class_idx], shap_vals[:, :, class_idx], x_input_df, idx=0, plot_type="waterfall", save_path=output_dir + "waterfall_classifier.png")
    # plot_shap(explainer_val[class_idx], shap_vals[:, :, class_idx], x_input_df, plot_type="beeswarm", save_path=output_dir + "beeswarm_classifier.png")

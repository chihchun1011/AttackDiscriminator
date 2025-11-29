import os
import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import umap
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import xgb
import dnn
from analysis_dnn_regressor import plot_shap_dnn
import pandas as pd
from feature_names_sim import all_feature_names
import shap
import time
import joblib
import mplhep as hep

matplotlib.use('Agg')


def plot_confusion_matrix(model, dataloader, device, output_dir):
    print("Generating predictions for confusion matrix...")

    all_preds, all_labels = [], []
    class_values = np.array([0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0])

    model.eval()
    with torch.no_grad():
        for data, labels in tqdm(dataloader, desc="Batches"):
            data = data.to(device)
            outputs = model(data)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy().squeeze().tolist())

    all_preds  = np.array(all_preds)
    all_labels = np.array(all_labels)
    acc = (all_preds == all_labels).mean()
    print(f"Testing Accuracy: {acc*100:.2f}%")

    # Row-normalized confusion matrix
    cm = confusion_matrix(all_labels, all_preds, normalize='true')

    # --- Fonts / style ---
    fontsize_labels    = 14
    fontsize_ticks     = 13
    fontsize_annot     = 14
    fontsize_cbar_lab  = 12
    fontsize_cbar_tick = 10
    fontsize_cms       = 16

    plt.style.use(hep.style.CMS)
    fig, ax = plt.subplots(figsize=(8.5, 6.5), constrained_layout=True)

    # Mask the UPPER triangle but KEEP the diagonal
    mask = np.triu(np.ones_like(cm, dtype=bool), k=1)

    # Heatmap (square cells)
    hm = sns.heatmap(
        cm,
        # mask=mask,
        annot=True, fmt=".2f",
        cmap="Blues",
        xticklabels=[f"{v:.3f}" for v in class_values],
        yticklabels=[f"{v:.3f}" for v in class_values],
        square=True,
        ax=ax,
        cbar_kws={"label": "Proportion"}
    )

    # Axes
    ax.set_xlabel("Predicted Attack Magnitude", fontsize=fontsize_labels)
    ax.xaxis.set_label_coords(0.68, -0.05)
    ax.set_ylabel("True Attack Magnitude", fontsize=fontsize_labels)
    ax.yaxis.set_label_coords(-0.1, 0.68)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=fontsize_ticks)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=fontsize_ticks)
    ax.minorticks_off()
    ax.tick_params(axis="both", which="major", length=4, width=0.8, top=False, right=False)

    # Annotation size
    for t in hm.texts:
        t.set_fontsize(fontsize_annot)

    # Colorbar
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=fontsize_cbar_tick)
    cbar.set_label("Proportion", rotation=270, labelpad=12,
                   fontsize=fontsize_cbar_lab, va="center")
    # If label alignment looks off, tweak next line:
    cbar.ax.yaxis.set_label_coords(2.5, 0.4)

    # CMS label
    hep.cms.label(ax=ax, data=False, label="Private Work", loc=0, fontsize=fontsize_cms, com=13.6)

    save_path = os.path.join(output_dir, "confusion_matrix.png")
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Confusion matrix saved to: {save_path}")

def plot_learning_curve(output_dir):

    data = np.load(output_dir + "training_metrics.npz")

    train_losses = data["train_losses"][:62]
    train_acces  = data["train_acces"][:62]
    val_losses   = data["val_losses"][:62]
    val_acces    = data["val_acces"][:62]

    epochs = range(1, len(train_losses) + 1)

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
    axes[0].plot(epochs, train_losses, label="Train Loss")
    axes[0].plot(epochs, val_losses, label="Validation Loss")
    axes[0].set_xlabel("Epoch", fontsize=fontsize_labels)
    axes[0].set_ylabel("Loss", fontsize=fontsize_labels)
    axes[0].tick_params(axis="both", labelsize=fontsize_ticks)
    axes[0].legend(fontsize=fontsize_legend)
    # axes[0].set_title("DNN Learning Curve (Loss)", fontsize=fontsize_title)

    # Grids
    axes[0].grid(which="major", linestyle="-", linewidth=0.5, alpha=0.7)
    axes[0].grid(which="minor", linestyle=":", linewidth=0.4, alpha=0.5)
    axes[0].minorticks_on()

    hep.cms.label(ax=axes[0], data=False, label="Private Work", loc=0, fontsize=fontsize_cms)

    # --- Accuracy subplot ---
    axes[1].plot(epochs, train_acces, label="Train Accuracy")
    axes[1].plot(epochs, val_acces, label="Validation Accuracy")
    axes[1].set_xlabel("Epoch", fontsize=fontsize_labels)
    axes[1].set_ylabel("Accuracy", fontsize=fontsize_labels)
    axes[1].tick_params(axis="both", labelsize=fontsize_ticks)
    axes[1].legend(fontsize=fontsize_legend)
    # axes[1].set_title("DNN Learning Curve (Accuracy)", fontsize=fontsize_title)

    # Grids
    axes[1].grid(which="major", linestyle="-", linewidth=0.5, alpha=0.7)
    axes[1].grid(which="minor", linestyle=":", linewidth=0.4, alpha=0.5)
    axes[1].minorticks_on()

    hep.cms.label(ax=axes[1], data=False, label="Private Work", loc=0, fontsize=fontsize_cms)

    plt.tight_layout()
    plt.savefig(output_dir + "accuracy_curve.png", dpi=300)
    plt.close(fig)

def compute_shap_values_dnn_classifier(model, background, sample, device, save_path=None):
    
    model.eval()

    def predict_fn(x):
        if isinstance(x, shap.utils._legacy.DenseData):
            x = x.data
        x_tensor = torch.tensor(x, dtype=torch.float32).to(device)
        with torch.no_grad():
            logits = model(x_tensor)
            probs = torch.softmax(logits, dim=1)
        return probs.cpu().numpy()

    start = time.time()
    explainer = shap.KernelExplainer(predict_fn, background)
    shap_values = explainer.shap_values(sample)  # List of 9 arrays (n_samples, n_features)
    elapsed = time.time() - start
    print(f"SHAP values computed in {elapsed:.2f} seconds for {sample.shape[0]} samples.")

    # Expected value: class-wise average probabilities on background
    expected_value = predict_fn(background).mean(axis=0)  # shape (9,)

    if save_path:
        joblib.dump((expected_value, shap_values), save_path)
        print(f"Saved SHAP values to {save_path}")
    return expected_value, shap_values


def main():
    # -------- Configuration -------- #
    data_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/large_5_restrict_20files/"
    # test_folder = data_root + "test_shuffled"
    test_folder = data_root + "_OOB_test" # test folder for OOB
    output_dir = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/output/dnn/a626_large5_restrict_20files_ip/"
    model_path = output_dir + "best_jet_model.pth"
    stats_path = os.path.join(data_root + "train_shuffled", "stat/feature_stats.npz")
    # stats_path = os.path.join(data_root + "_OOB", "stat/feature_stats.npz") # for OOB
    metrics_path = os.path.join(output_dir, "training_metrics.npz")
    output_dir = output_dir + "_OOBtest/" # for _OOBtest

    print(model_path)
    batch_size = 10000

    print("Running Analysis...")
    run_importance = False
    run_confusion = True
    run_lr_curve = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------- Load Feature Stats -------- #
    stats = np.load(stats_path)
    means, stds = stats["means"], stats["stds"]
    
    # -------- Load Dataset -------- #
    dataset = dnn.AttackedJetDataset(test_folder, means=means, stds=stds)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # -------- Load Model -------- #
    model = dnn.SimpleJetClassifier(num_classes=9).to(device)
    model.load_state_dict(torch.load(model_path)["model_state_dict"])
    model.eval()

    # Analysis

    if run_importance:
        compute_feature_importance(model, dataloader, device)

    if run_confusion:
        plot_confusion_matrix(model, dataloader, device, output_dir)

    if run_lr_curve:
        plot_learning_curve(output_dir)

    # # SHAP settings
    # use_saved_shap = False
    # shap_path = os.path.join(output_dir, "shap_dnn_classifier_7.joblib")

    # # Get background/sample tensors
    # X_list = []
    # count = 0
    # for batch_x, _ in dataloader:
    #     X_list.append(batch_x.numpy())  # Convert each batch to numpy immediately
    # X_np = np.concatenate(X_list, axis=0)

    # kmeans_path = os.path.join(output_dir, "background_kmeans_500.joblib")

    # if os.path.exists(kmeans_path):
    #     background = joblib.load(kmeans_path)
    #     print(f"Loaded existing KMeans background from {kmeans_path}")
    # else:
    #     print(f"Background file not found, computing KMeans...")
    #     start = time.time()
    #     background = shap.kmeans(X_np[:50000], 500)
    #     elapsed = time.time() - start
    #     print(f"[SHAP] KMeans summarization took {elapsed:.2f} seconds for 50,000 samples into 500 clusters.")

    #     joblib.dump(background, kmeans_path)
    #     print(f"Saved background to {kmeans_path}")

    # sample = X_np[70000:80000]

    # # Compute or load SHAP
    # if use_saved_shap:
    #     expected_val, shap_vals = joblib.load(shap_path)
    # else:
    #     expected_val, shap_vals = compute_shap_values_dnn_classifier(
    #         model,
    #         background=background,
    #         sample=sample,
    #         device=device,
    #         save_path=shap_path
    #     )

    # print("shap shape: ",shap_vals.shape)
    # print("explainer_val: ",expected_val)

    # # # Load unnormalized version for SHAP input display
    # # x_input_un, _ = xgb.AttackedJetDataset(test_folder)
    # # x_input_df = pd.DataFrame(x_input_un[:50], columns=all_feature_names)

    # # # Plot for class ?
    # # class_idx = 0
    # # plot_shap_dnn(expected_val[class_idx], shap_vals[:, :, class_idx], x_input_df, idx=0, plot_type="waterfall",
    # #                          save_path=os.path.join(output_dir, "shap_waterfall_cls0.png"))

    # # plot_shap_dnn(expected_val[class_idx], shap_vals[:, :, class_idx], x_input_df, plot_type="beeswarm",
    # #                          save_path=os.path.join(output_dir, "shap_beeswarm_cls0.png"))


if __name__ == "__main__":
    main()

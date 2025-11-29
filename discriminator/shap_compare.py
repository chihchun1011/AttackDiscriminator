import joblib
import os
import numpy as np
import pandas as pd
import shap
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from analysis_xgb_regressor import plot_shap
from analysis_dnn_regressor import plot_shap_dnn
from xgb import AttackedJetDataset
from feature_names_sim import all_feature_names 
import seaborn as sns
import collections
from matplotlib.colors import LogNorm
import glob
from sklearn.metrics.pairwise import cosine_similarity
from collections import defaultdict
import mplhep as hep

matplotlib.use('Agg')
# plt.style.use(hep.style.CMS)

def analyze_joint_prediction_outcomes(pred_xgb, pred_dnn, true_labels):
    """
    Analyze the intersection of prediction correctness for XGB and DNN.
    
    Returns:
        A dictionary with percentages of:
            - Both correct
            - XGB correct, DNN incorrect
            - XGB incorrect, DNN correct
            - Both incorrect
    """
    xgb_correct = pred_xgb == true_labels
    dnn_correct = pred_dnn == true_labels

    both_correct = np.sum(xgb_correct & dnn_correct)
    xgb_only_correct = np.sum(xgb_correct & ~dnn_correct)
    dnn_only_correct = np.sum(~xgb_correct & dnn_correct)
    both_wrong = np.sum(~xgb_correct & ~dnn_correct)

    total = len(true_labels)

    results = {
        "XGB correct - DNN correct": both_correct / total * 100,
        "XGB correct - DNN incorrect": xgb_only_correct / total * 100,
        "XGB incorrect - DNN correct": dnn_only_correct / total * 100,
        "XGB incorrect - DNN incorrect": both_wrong / total * 100,
    }

    print("Joint Prediction Outcome Percentages:")
    for k, v in results.items():
        print(f"  {k}: {v:.2f}%")

    return results

def plot_all_classes_for_sample(
    sample_idx,
    shap_vals_xgb,
    shap_vals_dnn,
    explainer_xgb,
    expected_val_dnn,
    x_input_df,
    xgb_plot_dir,
    dnn_plot_dir,
):
    os.makedirs(xgb_plot_dir, exist_ok=True)
    os.makedirs(dnn_plot_dir, exist_ok=True)

    for class_idx in range(9):
        plot_shap(
            explainer_value=explainer_xgb[class_idx],
            shap_values=shap_vals_xgb[:, :, class_idx],
            data=x_input_df,
            idx=sample_idx,
            save_path=os.path.join(xgb_plot_dir, f"sample{sample_idx+10000}_cls{class_idx}.png"),
        )

        plot_shap_dnn(
            explainer_value=expected_val_dnn[class_idx],
            shap_values=shap_vals_dnn[:, :, class_idx],
            data=x_input_df,
            idx=sample_idx,
            save_path=os.path.join(dnn_plot_dir, f"sample{sample_idx+10000}_cls{class_idx}.png"),
        )

def compute_mean_abs_shap(shap_values, pred_labels, true_labels):
    """
    Compute per-class mean absolute SHAP values for correctly predicted samples.
    
    Args:
        shap_values: numpy array of shape (n_samples, n_features, n_classes)
        pred_labels: (n_samples,) predicted class indices
        true_labels: (n_samples,) ground-truth class indices
        
    Returns:
        mean_abs_shap: (num_classes, n_features) array of average |SHAP| values (normalized within classes)
    """
    mean_abs_shap = []

    correct_mask = (pred_labels == true_labels)
    # print(correct_mask.shape)

    for cls in range(9):
        cls_mask = correct_mask & (true_labels == cls)
        cls_vals = np.abs(shap_values[cls_mask, :, cls])  # (n_samples_cls, n_features)
        # print(cls_vals.shape)
        
        if cls_vals.shape[0] > 0:
            cls_vals = np.abs(cls_vals) / np.abs((np.sum(cls_vals, axis=1, keepdims=True) + 1e-8))
            cls_mean = np.mean(cls_vals, axis=0)
        else:
            print("no value for this class")
            cls_mean = np.zeros(shap_values.shape[1])
        
        mean_abs_shap.append(cls_mean)

    mean_abs_shap = np.array(mean_abs_shap)
    class_sums = mean_abs_shap.sum(axis=1, keepdims=True) + 1e-8

    return mean_abs_shap / class_sums # (num_classes, n_features)

def plot_top_shap_features(mean_abs_shap, feature_names, output_dir, model_name):
    os.makedirs(output_dir, exist_ok=True)

    # print(mean_abs_shap.shape)
    for cls in range(9):
        cls_shap = mean_abs_shap[cls]
        # print(cls_shap.shape)
        top_indices = np.argsort(cls_shap)[-10:][::-1]
        top_features = [feature_names[i] for i in top_indices]
        top_values = cls_shap[top_indices]
        plt.figure(figsize=(8, 5))
        plt.barh(top_features, top_values)
        plt.xlabel("(Per Class) Normalized Mean |SHAP|")
        plt.title(f"{model_name} - Class {cls} Top 10 Features\n(Feature Importances Normalized Within Class)")
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{model_name}_cls{cls}_top10.png"))
        plt.close()

def get_topk_feature_indices(mean_abs_shap, top_k=20):
    """
    For *General* Importance
    Select indices of top-k most important features based on total mean(|SHAP|) across classes.
    
    Args:
        mean_abs_shap: (num_classes, num_features)
    
    Returns:
        top_k_indices: list of int
    """
    feature_importance = np.sum(mean_abs_shap, axis=0)  # shape: (num_features,)
    print(feature_importance.shape)
    top_k_indices = np.argsort(feature_importance)[::-1][:top_k]
    return top_k_indices

def plot_perclass_heatmap(mean_abs_shap, top_k_indices, feature_names, vmin=None, vmax=None, save_path=None):
    """
    Plot a heatmap for the top-k most important features across classes.
    
    Args:
        mean_abs_shap: (num_classes, num_features)
        top_k_indices: indices of top-k features
        feature_names: list of feature names
        vmin, vmax: global min/max for color normalization across plots
        save_path: optional path to save the figure
    """
    top_k_shap = mean_abs_shap[:, top_k_indices].T  # shape: (top_k, num_classes)
    top_k_names = [feature_names[i] for i in top_k_indices]

    plt.figure(figsize=(12, 8))
    sns.heatmap(
        top_k_shap,
        annot=False,
        vmin=vmin,
        vmax=vmax,
        norm=LogNorm(vmin=max(vmin, 1e-8), vmax=vmax),
        cmap="Spectral", 
        yticklabels=top_k_names,
        xticklabels=[f"{i * 0.125:.3f}" for i in range(mean_abs_shap.shape[0])]
    )
    plt.xlabel("Attack Magnitude")
    plt.ylabel("Top 20 Features")
    plt.title("(per Class) Normalized Mean Absolute SHAP Values (Top 20 Features)")
    cbar = plt.gcf().axes[-1]
    cbar.set_ylabel("(per Class) Normalized Mean |SHAP|", rotation=270, labelpad=15)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Saved heatmap to {save_path}")
    plt.show()

def normalize_per_feature(matrix):
    row_sums = matrix.sum(axis=0, keepdims=True) + 1e-8
    return matrix / row_sums

def plot_class_cosine_similarity(shap_matrix, model_name, save_path=None):
    """
    Plot cosine similarity between class-wise SHAP vectors with CMS style.
    Only lower-triangle + diagonal is shown (matrix is symmetric).
    """
    # ---- Font settings ----
    fontsize_labels = 14
    fontsize_cms    = 16
    # -----------------------

    # Compute cosine similarity
    similarity = cosine_similarity(shap_matrix)
    print("Cosine similarity matrix shape:", similarity.shape)

    # CMS style
    plt.style.use(hep.style.CMS)
    fig, ax = plt.subplots(figsize=(8, 6), constrained_layout=True)

    # ---- Mask upper triangle but keep diagonal ----
    mask = np.triu(np.ones_like(similarity, dtype=bool), k=1)

    # Plot heatmap
    sns.heatmap(
        similarity,
        mask=mask,
        xticklabels=[f"{i*0.125:.3f}" for i in range(shap_matrix.shape[0])],
        yticklabels=[f"{i*0.125:.3f}" for i in range(shap_matrix.shape[0])],
        cmap="Spectral",
        vmin=0.7,
        vmax=1,
        annot=True,
        annot_kws={"size": 13},
        fmt=".2f",
        ax=ax,
        square=True
    )

    # Axis labels
    ax.set_xlabel("True Attack Magnitude", fontsize=fontsize_labels)
    ax.xaxis.set_label_coords(0.68, -0.05)
    ax.set_ylabel("True Attack Magnitude", fontsize=fontsize_labels)
    ax.yaxis.set_label_coords(-0.1, 0.68)

    # Tick labels
    ax.tick_params(axis="both", which="major", labelsize=13,
                   length=4, width=0.8, right=False, top=False)
    ax.minorticks_off()
    ax.set_xticklabels(ax.get_xticklabels(), rotation=0, fontsize=13)

    # Colorbar
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=10)
    cbar.ax.yaxis.set_label_position("right")
    cbar.set_label("Cosine Similarity", rotation=270, labelpad=20,
                   fontsize=14, va="center")
    cbar.ax.yaxis.set_label_coords(3.0, 0.4)

    # CMS label
    hep.cms.label(ax=ax, data=False, label="Private Work", loc=0, fontsize=fontsize_cms, com=13.6)

    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Saved to {save_path}")
    plt.close()


def compute_q2_mean_abs_shap(shap_vals, preds, trues, group="correct", num_classes=9):
    """
    Compute per-class mean(|SHAP|) for selected samples.
    
    Args:
        shap_vals: (n_samples, n_features, n_classes)
        preds: (n_samples,) predicted class indices
        trues: (n_samples,) true class indices
        group: one of ["correct", "incorrect_true", "incorrect_pred"]
        num_classes: total number of classes

    Returns:
        norm_mean_abs_shap: (n_features, n_classes) — normalized within each class
    """
    shap_vals = np.abs(shap_vals)
    
    if group == "correct":
        mask = (preds == trues)
        class_indices = trues[mask]
    elif group == "incorrect_true":
        mask = (preds != trues)
        class_indices = trues[mask]
    elif group == "incorrect_pred":
        mask = (preds != trues)
        class_indices = preds[mask].astype(int)
    else:
        raise ValueError("group must be one of: 'correct', 'incorrect_true', 'incorrect_pred'")
    
    group_shap = shap_vals[mask]  # shape: (n_samples_selected, n_features, n_classes)
    print("after selection: ",group_shap.shape)
    
    # Initialize sum and count for each class
    shap_sum = np.zeros((num_classes, shap_vals.shape[1]))  # (n_classes, n_features)
    class_counts = np.zeros(num_classes)

    for i, cls in enumerate(class_indices):

        # Take SHAP values for this sample's relevant class
        cls_vals = group_shap[i, :, cls]  # (n_features,)
        
        # Per-sample normalization
        cls_vals = np.abs(cls_vals) / (np.abs(np.sum(cls_vals)) + 1e-8)

        shap_sum[cls] += cls_vals
        class_counts[cls] += 1

    print("class count: ", class_counts)
    # Avoid division by zero
    class_counts[class_counts == 0] = 1
    mean_abs_shap = shap_sum / class_counts[:, None]  # (n_classes, n_features)

    # Normalize within each class
    class_sums = mean_abs_shap.sum(axis=1, keepdims=True) + 1e-8
    norm_mean_abs_shap = mean_abs_shap / class_sums

    return norm_mean_abs_shap  # shape: (n_classes, n_features)

def plot_q2_group_contributions(correct_shap, incorrect_true_shap, incorrect_pred_shap, 
                                top_k_indices, feature_names, model_name, save_path=None):
    """
    Plot per-group feature contributions for top-k features using grouped bar plot (CMS style).
    """

    # --- Font & style settings ---
    fontsize_labels   = 14
    fontsize_ticks    = 12
    fontsize_legend   = 10
    fontsize_cms      = 16
    fontsize_title    = 14
    # -----------------------------

    # Compute overall importance (mean across classes)
    correct_vals = correct_shap.mean(axis=0)[top_k_indices]
    incorrect_true_vals = incorrect_true_shap.mean(axis=0)[top_k_indices]
    incorrect_pred_vals = incorrect_pred_shap.mean(axis=0)[top_k_indices]

    # Normalize so sum across features = 1 (for 9 classes)
    total_sum = 9
    correct_vals /= total_sum
    incorrect_true_vals /= total_sum
    incorrect_pred_vals /= total_sum

    # Replace top_k_names with LaTeX strings you provided
    # top_k_names = [
    #     r"$\frac{\vec{p}_{\text{track}} \cdot \hat{p}_{\text{jet}}}{|\vec{p}_{\text{jet}}|}$ (CPF 1)",
    #     r"$\eta_{\text{rel}}(\text{track}, \text{jet})\;(\text{CPF 1})$",
    #     r"$\vec{p}_{\text{track}}  \cdot \hat{p}_{\text{jet}}\;(\text{CPF 1})$",
    #     r"$\Delta R(\text{track}, \text{jet})\;(\text{CPF 1})$",
    #     r"$p_{T,\text{rel}}(\text{track}, \text{jet})\;(\text{CPF 1})$",
    #     r"$\frac{p_{T,\text{track}}}{p_{T,\text{jet}}}$ (CPF 1)",
    #     r"$\eta_{\text{rel}}(\text{track}, \text{jet})\;(\text{CPF 3})$",
    #     r"$\text{jet}\ p_{T}$",
    #     r"$N_{\text{NPF}}$",
    #     r"$\text{jet}\ \eta$",
    #     r"$\frac{\vec{p}_{\text{track}}  \cdot \hat{p}_{\text{jet}}}{|\vec{p}_{\text{jet}}|}$ (CPF 3)",
    #     r"$\vec{p}_{\text{track}} \cdot \hat{p}_{\text{jet}} \;(\text{CPF 3})$",
    #     r"$\Delta R(\mathrm{SV}, \mathrm{jet}) \; (\mathrm{SV}\,1)$",
    #     r"$\eta_{\text{rel}}(\text{track}, \text{jet})\;(\text{CPF 2})$",
    #     r"$N_{\text{CPF}}$"
    # ]

    top_k_names = [
        r"$\eta_{\text{rel}}(\text{track}, \text{jet})\;(\text{CPF 2})$",
        r"$\frac{\vec{p}_{\text{track}} \cdot \hat{p}_{\text{jet}}}{|\vec{p}_{\text{jet}}|}$ (CPF 2)",
        r"$\eta_{\text{rel}}(\text{track}, \text{jet})\;(\text{CPF 3})$",
        r"$\frac{\vec{p}_{\text{track}} \cdot \hat{p}_{\text{jet}}}{|\vec{p}_{\text{jet}}|}$ (CPF 3)",
        r"$\eta_{\text{rel}}(\text{track}, \text{jet})\;(\text{CPF 1})$",
        r"$\text{jet}\ p_{T}$",
        r"$\frac{\vec{p}_{\text{track}} \cdot \hat{p}_{\text{jet}}}{|\vec{p}_{\text{jet}}|}$ (CPF 4)",
        r"$\frac{\vec{p}_{\text{track}} \cdot \hat{p}_{\text{jet}}}{|\vec{p}_{\text{jet}}|}$ (CPF 1)",
        r"$\eta_{\text{rel}}(\text{track}, \text{jet})\;(\text{CPF 4})$",
        r"$\eta_{\text{rel}}(\text{track}, \text{jet})\;(\text{CPF 5})$",
        r"$\frac{\vec{p}_{\text{track}} \cdot \hat{p}_{\text{jet}}}{|\vec{p}_{\text{jet}}|}$ (CPF 5)",
        r"$\eta_{\text{rel}}(\text{track}, \text{jet})\;(\text{CPF 6})$",
        r"$\frac{\vec{p}_{\text{track}} \cdot \hat{p}_{\text{jet}}}{|\vec{p}_{\text{jet}}|}$ (CPF 6)",
        r"$\cos\theta(\vec{p}_{SV}, \vec{r}_{PV\to SV})$ (SV 1)",
        r"$\frac{\vec{p}_{\text{track}} \cdot \hat{p}_{\text{jet}}}{|\vec{p}_{\text{jet}}|}$ (CPF 7)",

    ]
    # Ensure alignment with top_k_indices length
    top_k_names = top_k_names[:len(top_k_indices)]

    x = np.arange(len(top_k_names))  # feature positions
    width = 0.25

    plt.style.use(hep.style.CMS)
    fig, ax = plt.subplots(figsize=(14, 6))

    # Bar plots
    ax.bar(x - width, correct_vals, width=width, label='Correct Prediction')
    ax.bar(x,         incorrect_true_vals, width=width, label='Incorrect – True Class Attribution')
    ax.bar(x + width, incorrect_pred_vals, width=width, label='Incorrect – Predicted Class Attribution')

    # X-axis
    ax.set_xticks(x)
    ax.set_xticklabels(top_k_names, rotation=45, ha='right', fontsize=15)

    # Labels
    ax.set_ylabel("Normalized |SHAP|", fontsize=15)
    ax.set_xlabel("Feature", fontsize=15)

    # Y-scale
    ax.set_yscale("log")  # comment out if not wanted
    ax.tick_params(axis="y", labelsize=fontsize_ticks)

    # Grid
    ax.grid(True, which="both", axis="y", linestyle="--", alpha=0.6)

    # Legend
    plt.legend(
        title="Prediction Group",
        title_fontsize=14,   # smaller font size for title
        fontsize=12,         # font size for legend labels
        loc="best"
    )

    # CMS label
    hep.cms.label(ax=ax, data=False, label="Private Work", loc=0, fontsize=fontsize_cms, com=13.6)

    # Title
    # ax.set_title(f"{model_name}: Feature Attribution by Prediction Group", fontsize=fontsize_title)

    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300)
        print(f"Saved plot to {save_path}")
    plt.close(fig)

def compute_q3_misleading_metrics(
    shap_vals,               # (n_samples, n_features, n_classes)
    preds, trues,            # (n_samples,)
    feature_indices=None,    # list[int] or None -> use all features
    stratify="true",         # "true" or "pair"  (per true class OR per (true->pred) pair)
):
    """
    Returns a dict with:
      - feat_idx: (k,)
      - delta_macro_mean: (k,)           # macro mean over strata (equal weight)
      - delta_sem_fe: (k,)               # fixed-effect SEM across strata
      - delta_sem_re: (k,)               # random-effects-like SEM (adds between-stratum variance)
      - mag_macro_mean: (k,)
      - mag_sem_fe: (k,)
      - mag_sem_re: (k,)
      - per_stratum: list of (key, n, delta_mean_t, delta_sem_t, mag_mean_t, mag_sem_t)
        where key is 't=<cls>' or 't=<cls>->p=<cls>' depending on stratify
    Notes:
      * Only misclassified samples are used.
      * Per-sample normalization is done before aggregation.
      * Macro = simple average over strata present (equal weight).
    """
    n_samples, n_features, n_classes = shap_vals.shape
    if feature_indices is None:
        feature_indices = np.arange(n_features)
    feat_idx = np.array(feature_indices, dtype=int)

    # 1) Select incorrect samples
    wrong_mask = (preds != trues)
    if not np.any(wrong_mask):
        raise ValueError("No misclassified samples found.")
    sv = shap_vals[wrong_mask]                    # (n_wrong, n_features, n_classes)
    pr = preds[wrong_mask].astype(int)            # (n_wrong,)
    tr = trues[wrong_mask].astype(int)            # (n_wrong,)

    # 2) Build per-sample Δ and M after per-sample normalization (to pred_shap)
    #    Δ_i = pred_norm - true_norm
    #    M_i = 0.5 * (|pred_norm| + |true_norm|)
    deltas = np.empty((sv.shape[0], feat_idx.size), dtype=float)
    mags   = np.empty((sv.shape[0], feat_idx.size), dtype=float)

    for i in range(sv.shape[0]):
        sp = sv[i, :, pr[i]]   # shap for predicted class
        st = sv[i, :, tr[i]]   # shap for true class

        denom = np.abs(np.sum(sp)) + 1e-8
        spn = sp / denom
        stn = st / denom

        p = spn[feat_idx]
        t = stn[feat_idx]
        deltas[i, :] = p - t
        mags[i, :]   = 0.5 * (np.abs(p) + np.abs(t))

    # 3) Stratify and compute within-stratum means and SEMs (SEM = std/sqrt(n))
    strata = defaultdict(list)  # key -> list of sample indices
    if stratify == "true":
        for i in range(sv.shape[0]):
            key = f"t={tr[i]}"
            strata[key].append(i)
    elif stratify == "pair":
        for i in range(sv.shape[0]):
            key = f"t={tr[i]}->p={pr[i]}"
            strata[key].append(i)
    else:
        raise ValueError("stratify must be 'true' or 'pair'")

    per_stratum = []  # list of (key, n, delta_mean_t, delta_sem_t, mag_mean_t, mag_sem_t)
    for key, idxs in strata.items():
        idxs = np.asarray(idxs, dtype=int)
        n_t = idxs.size

        d_t = deltas[idxs, :]                      # (n_t, k)
        m_t = mags[idxs, :]                        # (n_t, k)

        # Within-stratum mean and SEM (per feature)
        d_mean_t = d_t.mean(axis=0)
        m_mean_t = m_t.mean(axis=0)

        # ddof=1 for sample std; guard n_t=1
        if n_t > 1:
            d_sem_t = d_t.std(axis=0, ddof=1) / np.sqrt(n_t)
            m_sem_t = m_t.std(axis=0, ddof=1) / np.sqrt(n_t)
        else:
            d_sem_t = np.zeros_like(d_mean_t)
            m_sem_t = np.zeros_like(m_mean_t)

        per_stratum.append((key, n_t, d_mean_t, d_sem_t, m_mean_t, m_sem_t))

    # keep only strata that exist
    K = len(per_stratum)
    print("num of strate: ", K)
    if K == 0:
        raise ValueError("No strata present after filtering misclassified samples.")

    # Stack per-stratum arrays (K, k)
    d_means = np.vstack([s[2] for s in per_stratum])
    d_sems  = np.vstack([s[3] for s in per_stratum])
    m_means = np.vstack([s[4] for s in per_stratum])
    m_sems  = np.vstack([s[5] for s in per_stratum])

    # 4) Macro-averaged means (equal weight over strata present)
    delta_macro_mean = d_means.mean(axis=0)
    mag_macro_mean   = m_means.mean(axis=0)

    # 5) Fixed-effect SEM across strata (equal weight): sqrt(sum(SEM_t^2))/K
    delta_sem_fe = np.sqrt((d_sems**2).sum(axis=0)) / K
    mag_sem_fe   = np.sqrt((m_sems**2).sum(axis=0)) / K

    # 6) Random-effects-like SEM: within + between components
    # between-stratum variance (per feature), ddof=1; guard K=1
    if K > 1:
        d_between_var = ((d_means - delta_macro_mean[None, :])**2).sum(axis=0) / (K - 1)
        m_between_var = ((m_means - mag_macro_mean[None, :])**2).sum(axis=0) / (K - 1)
    else:
        d_between_var = np.zeros_like(delta_macro_mean)
        m_between_var = np.zeros_like(mag_macro_mean)

    d_within_var = (d_sems**2).sum(axis=0) / (K**2)   # FE variance term
    m_within_var = (m_sems**2).sum(axis=0) / (K**2)

    delta_sem_re = np.sqrt(d_within_var + d_between_var / K)
    mag_sem_re   = np.sqrt(m_within_var + m_between_var / K)

    return feat_idx, delta_macro_mean, delta_sem_fe, delta_sem_re, per_stratum

# def plot_q3_misleading_metrics(
#     feature_names, feat_idx,
#     delta_mean, delta_std=None,
#     model_name="Model", save_path=None
# ):
#     """
#     Bar plot of misleadingness (Δ = pred − true).
#     Adds horizontal lines showing error boundaries.
#     """
#     top_names = [feature_names[i] for i in feat_idx]
#     x = np.arange(len(top_names))

#     fig, ax1 = plt.subplots(figsize=(14, 5))

#     # Left axis: signed delta (bar)
#     bars = ax1.bar(
#         x, delta_mean,
#         yerr=delta_std if delta_std is not None else None,
#         alpha=0.8, label="Δ (pred - true)", color="#4C78A8"
#     )
#     ax1.axhline(0, color="k", linewidth=0.8)
#     ax1.set_ylabel("Δ (normalized SHAP)\n(pred − true)")
#     ax1.set_xticks(x)
#     ax1.set_xticklabels(top_names, rotation=45, ha='right')

#     # If error bars provided, add horizontal boundary lines
#     if delta_std is not None:
#         for xi, mu, std in zip(x, delta_mean, delta_std):
#             upper = mu + std
#             lower = mu - std
#             ax1.hlines([upper, lower],  # y-values
#                        xi - 0.4, xi + 0.4,  # x-range around the bar
#                        colors="red", linestyles="--", linewidth=1.2, alpha=0.6)

#     # Legends
#     lines1, labels1 = ax1.get_legend_handles_labels()
#     ax1.legend(lines1, labels1, loc="upper right", title="Metrics")

#     plt.title(f"{model_name}: Misleading vs. Influence (Incorrect Samples)")
#     plt.grid(True, axis="y", linestyle="--", alpha=0.4)
#     plt.tight_layout()

#     if save_path:
#         plt.savefig(save_path, dpi=300)
#         print(f"Saved plot to {save_path}")

def plot_q3_misleading_metrics(
    feature_names, feat_idx,
    delta_mean,
    delta_sem_fe=None,   # fixed-effect SEM
    delta_sem_re=None,   # random-effects-like SEM (with heterogeneity)
    model_name="Model",
    save_path=None,
    bar_color="#4C78A8",
    re_color="#E45756",
    fe_capsize=3,
):
    """
    Bar plot of misleadingness (Δ = pred − true) with both FE and RE SEMs:
      - FE SEM shown as standard error bars on bars
      - RE SEM shown as dashed outer bounds (±RE) across bar width
    """
    names = [feature_names[i] for i in feat_idx]
    x = np.arange(len(names))

    fig, ax = plt.subplots(figsize=(14, 5))

    # FE error bars on bars (if provided)
    yerr = delta_sem_fe if delta_sem_fe is not None else None
    bars = ax.bar(x, delta_mean, yerr=yerr, color=bar_color, alpha=0.9,
                  label="Δ (pred − true) with FE SEM" if yerr is not None else "Δ (pred − true)",
                  capsize=fe_capsize)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_ylabel("Δ (normalized SHAP)\n(pred − true)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=45, ha='right')

    # RE dashed bounds (±RE) if provided
    re_handle = None
    if delta_sem_re is not None:
        for xi, mu, re in zip(x, delta_mean, delta_sem_re):
            upper = mu + re
            lower = mu - re
            ax.hlines([upper, lower], xi - 0.42, xi + 0.42,
                      colors=re_color, linestyles="--", linewidth=1.2, alpha=0.8)
        # dummy handle for legend
        re_handle = Line2D([0], [0], color=re_color, linestyle="--", linewidth=1.5,
                           label="RE SEM bounds (±)")

    # Legend
    handles, labels = ax.get_legend_handles_labels()
    if re_handle is not None:
        handles.append(re_handle)
        labels.append("RE SEM bounds (±)")
    ax.legend(handles, labels, loc="upper right", title="Uncertainty")

    plt.title(f"{model_name}: Misleadingness with FE & RE SEM (Incorrect Samples)")
    plt.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Saved plot to {save_path}")

def plot_q2q3_combined(
    # --- Q2 inputs ---
    correct_shap, incorrect_true_shap, incorrect_pred_shap,   # (n_classes, n_features)
    top_k_indices, feature_names,                              # list[int], list[str]
    # --- Q3 inputs ---
    feat_idx,                  # array of feature indices used in Q3 (should match top_k_indices order)
    delta_mean,                # (k,)
    delta_sem_fe=None,         # (k,) fixed-effect SEM
    delta_sem_re=None,         # (k,) random-effects-like SEM
    # --- options ---
    model_name="Model",
    log_y_q2=True,             # log scale for Q2 panel (y-axis)
    fe_capsize=3,
    bar_color_q3="#4C78A8",
    re_color_q3="#E45756",
    save_path=None
):
    """
    Create a 1x2 vertically stacked figure with shared x-axis (feature names):
      Top: Q2 grouped bars (Correct, Incorrect-True, Incorrect-Pred) on selected features
      Bottom: Q3 misleadingness Δ bars with FE SEM and RE bounds (±).
    Notes:
      * Assumes `feat_idx` corresponds to the same selected features as `top_k_indices`.
        If not, the function will align them by index intersection and consistent ordering.
    """

    # ----- Ensure consistent feature order across Q2 and Q3 -----
    top_k_indices = np.array(top_k_indices, dtype=int)
    feat_idx = np.array(feat_idx, dtype=int)

    # keep intersection and preserve the order of top_k_indices
    common = [i for i in top_k_indices if i in set(feat_idx)]
    if len(common) == 0:
        raise ValueError("No overlap between top_k_indices and feat_idx for Q3.")
    # map Q3 arrays to this common order
    # build a lookup from feat_idx -> position in delta_mean arrays
    pos = {int(f): j for j, f in enumerate(feat_idx)}
    q3_order = np.array([pos[int(f)] for f in common], dtype=int)

    # slice Q3 arrays to common order
    d_mean   = delta_mean[q3_order]
    d_sem_fe = (delta_sem_fe[q3_order] if delta_sem_fe is not None else None)
    d_sem_re = (delta_sem_re[q3_order] if delta_sem_re is not None else None)

    # slice Q2 arrays to the same common order
    # compute overall importance (mean over classes), then pick features in `common`
    correct_vals         = correct_shap.mean(axis=0)[common]
    incorrect_true_vals  = incorrect_true_shap.mean(axis=0)[common]
    incorrect_pred_vals  = incorrect_pred_shap.mean(axis=0)[common]

    # If you kept a 1/9 normalization earlier, do it here (optional)
    total_sum = 9.0
    correct_vals        /= total_sum
    incorrect_true_vals /= total_sum
    incorrect_pred_vals /= total_sum

    # feature names in the common order
    names = [feature_names[i] for i in common]
    k = len(names)
    x = np.arange(k)

    # ----- Build the figure -----
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [2, 2]}
    )

    # ===== TOP: Q2 grouped bars =====
    width = 0.28
    ax_top.bar(x - width, correct_vals,        width=width, label='corr')
    ax_top.bar(x,         incorrect_true_vals, width=width, label='err-pred')
    ax_top.bar(x + width, incorrect_pred_vals, width=width, label='err-true')

    ax_top.set_ylabel("Normalized |SHAP| (Σ across features = 1)")
    if log_y_q2:
        ax_top.set_yscale("log")
    ax_top.grid(True, which="both", axis="y", linestyle="--", alpha=0.5)
    ax_top.set_title(f"{model_name}: Feature Attribution by Prediction Outcome")
    ax_top.legend(title="Prediction Outcome")

    # ===== BOTTOM: Q3 misleadingness Δ with FE & RE =====
    yerr = d_sem_fe if d_sem_fe is not None else None
    bars = ax_bot.bar(
        x, d_mean, yerr=yerr, capsize=fe_capsize,
        color=bar_color_q3, alpha=0.9,
        label="Δ (pred − true) with FE SEM" if yerr is not None else "Δ (pred − true)"
    )
    ax_bot.axhline(0, color="k", linewidth=0.8)

    # RE dashed bounds (±RE) if provided
    re_handle = None
    if d_sem_re is not None:
        for xi, mu, re in zip(x, d_mean, d_sem_re):
            upper = mu + re
            lower = mu - re
            ax_bot.hlines([upper, lower], xi - 0.42, xi + 0.42,
                          colors=re_color_q3, linestyles="--", linewidth=1.2, alpha=0.8)
        re_handle = Line2D([0], [0], color=re_color_q3, linestyle="--", linewidth=1.5,
                           label="RE SEM bounds (±)")

    # Legend for bottom
    handles, labels = ax_bot.get_legend_handles_labels()
    if re_handle is not None:
        handles.append(re_handle)
        labels.append("RE SEM bounds (±)")
    ax_bot.legend(handles, labels, loc="upper right", title="Uncertainty")

    ax_bot.set_ylabel("Δ (normalized SHAP)\n(pred − true)")
    ax_bot.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_bot.set_title(f"{model_name}:  Attribution contrast at decision boundary (errors only)")

    # ----- Shared x-axis: feature names -----
    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(names, rotation=45, ha='right')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
        print(f"Saved combined plot to {save_path}")



output_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/output/"
data_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/"
test_folder = data_root+"large_5_restrict_20files/test_shuffled"
# test_folder = data_root+"large_5_restrict_20files/_OOB_test" #OOB

# xgb_output_dir = os.path.join(output_root, "xgb/all626_large5_restrict/_OOBtest/")
# dnn_output_dir = os.path.join(output_root, "dnn/a626_large5_restrict_20files_ip/_OOBtest/")

xgb_output_dir = os.path.join(output_root, "xgb/all626_large5_restrict/")
dnn_output_dir = os.path.join(output_root, "dnn/a626_large5_restrict_20files_ip/")

xgb_labels_path = os.path.join(xgb_output_dir, "labels_with_preds.joblib")
dnn_labels_path = os.path.join(dnn_output_dir, "labels_with_preds.joblib")

xgb_files = sorted(glob.glob(os.path.join(xgb_output_dir, "shap_xgb_classifier_*.joblib")))[:5]
dnn_files = sorted(glob.glob(os.path.join(dnn_output_dir, "shap_dnn_classifier_*.joblib")))[:5]

# print(xgb_files)
# print(dnn_files)
# --- Load Labels Compare Predictions ---
xgb_labels = joblib.load(xgb_labels_path)
dnn_labels = joblib.load(dnn_labels_path)

true_xgb = np.array(xgb_labels["true_labels"])
true_dnn = np.array(dnn_labels["true_labels"])
pred_xgb = np.array(xgb_labels["pred_classes"])
pred_dnn = np.array(dnn_labels["pred_classes"])

assert np.array_equal(true_xgb, true_dnn)

# DNN vs. True
dnn_mismatch = pred_dnn != true_dnn
num_dnn_wrong = np.sum(dnn_mismatch)
print(f"[DNN] Misclassified {num_dnn_wrong} out of {len(pred_dnn)} samples ({100 * num_dnn_wrong / len(pred_dnn):.2f}%)")

# XGB vs. True
xgb_mismatch = pred_xgb != true_xgb
num_xgb_wrong = np.sum(xgb_mismatch)
print(f"[XGB] Misclassified {num_xgb_wrong} out of {len(pred_xgb)} samples ({100 * num_xgb_wrong / len(pred_xgb):.2f}%)")

# analyze_joint_prediction_outcomes(pred_xgb[:100000], pred_dnn[:100000], true_xgb[:100000])

print("true: ",true_xgb[10000:10010])
print("pred_xgb: ",pred_xgb[10000:10010])
print("pred_dnn: ",pred_dnn[10000:10010])

# --- Class Count ---
# class_counts = collections.Counter(true_xgb[10000:20000])
# sorted_counts = sorted(class_counts.items())

# # Print stats
# print("\nClass distribution:")
# for cls, count in sorted_counts:
#     ratio = count / len(true_xgb)
#     print(f"Class {cls}: {count} samples ({ratio:.2%})")

# --- Load SHAP values (XGB) ---
shap_vals_xgb_all = []
for f in xgb_files:
    expected_val_xgb, shap_vals = joblib.load(f)
    shap_vals_xgb_all.append(shap_vals)
shap_vals_xgb = np.concatenate(shap_vals_xgb_all, axis=0)
print("Total XGB SHAP shape:", shap_vals_xgb.shape)

# --- Load SHAP values (DNN) ---
shap_vals_dnn_all = []
for f in dnn_files:
    expected_val_dnn, shap_vals = joblib.load(f)
    shap_vals_dnn_all.append(shap_vals)
shap_vals_dnn = np.concatenate(shap_vals_dnn_all, axis=0)
print("Combined DNN SHAP shape:", shap_vals_dnn.shape)

## --- Q1. Ordinal class relationship ---

mean_abs_shap_xgb = compute_mean_abs_shap(shap_vals_xgb, pred_xgb[:50000], true_xgb[:50000])
mean_abs_shap_dnn = compute_mean_abs_shap(shap_vals_dnn, pred_dnn[:50000], true_dnn[:50000])

# # # plot_top_shap_features(mean_abs_shap_xgb, all_feature_names, os.path.join(xgb_output_dir, "shap_importance_class"), "XGB")
# # # plot_top_shap_features(mean_abs_shap_dnn, all_feature_names, os.path.join(dnn_output_dir, "shap_importance_class"), "DNN")
top_k_dnn = get_topk_feature_indices(mean_abs_shap_dnn, top_k=20)
top_k_xgb = get_topk_feature_indices(mean_abs_shap_xgb, top_k=20)

dnn_vals = mean_abs_shap_dnn[:, top_k_dnn]
xgb_vals = mean_abs_shap_xgb[:, top_k_xgb]

global_min = min(dnn_vals.min(), xgb_vals.min())
global_max = max(dnn_vals.max(), xgb_vals.max())

# # mean_abs_shap_dnn_norm = normalize_per_feature(mean_abs_shap_dnn)
# # mean_abs_shap_xgb_norm = normalize_per_feature(mean_abs_shap_dnn)

print(global_min, global_max)

# plot_perclass_heatmap(mean_abs_shap_dnn, top_k_dnn, feature_names=all_feature_names,vmin=global_min, vmax=global_max,
#                   save_path=os.path.join(dnn_output_dir, "shap_heatmap_top20_dnn.png"))
# plot_perclass_heatmap(mean_abs_shap_xgb, top_k_xgb, feature_names=all_feature_names,vmin=global_min, vmax=global_max,
#                   save_path=os.path.join(xgb_output_dir, "shap_heatmap_top20_xgb.png"))

# # plot_perclass_heatmap(mean_abs_shap_dnn_norm, top_k_dnn, feature_names=all_feature_names,vmin=0, vmax=0.4,
# #                   save_path=os.path.join(dnn_output_dir, "shap_heatmap_norm_top20_dnn.png"))
# # plot_perclass_heatmap(mean_abs_shap_xgb_norm, top_k_xgb, feature_names=all_feature_names,vmin=0, vmax=0.4,
# #                   save_path=os.path.join(xgb_output_dir, "shap_heatmap_norm_top20_xgb.png"))

# # --- Q1.2. Quantify Ordinal class relationship ---
# plot_class_cosine_similarity(mean_abs_shap_xgb, "XGBoost", save_path=os.path.join(xgb_output_dir, "cos_sim_xgb.png"))
# plot_class_cosine_similarity(mean_abs_shap_dnn, "DNN", save_path=os.path.join(dnn_output_dir, "cos_sim_dnn.png"))

# # --- Q2. Correct vs. Incorrect Prediction ---

xgb_correct_shap = compute_q2_mean_abs_shap(shap_vals_xgb, pred_xgb[:50000], true_xgb[:50000], group="correct") #(num_classes, num_features)
xgb_incorrect_true_shap = compute_q2_mean_abs_shap(shap_vals_xgb, pred_xgb[:50000], true_xgb[:50000], group="incorrect_true")
xgb_incorrect_pred_shap = compute_q2_mean_abs_shap(shap_vals_xgb, pred_xgb[:50000], true_xgb[:50000], group="incorrect_pred")

top_k_xgb = get_topk_feature_indices(xgb_correct_shap+xgb_incorrect_true_shap+xgb_incorrect_pred_shap, top_k=15)

dnn_correct_shap = compute_q2_mean_abs_shap(shap_vals_dnn, pred_dnn[:50000], true_dnn[:50000], group="correct")
dnn_incorrect_true_shap = compute_q2_mean_abs_shap(shap_vals_dnn, pred_dnn[:50000], true_dnn[:50000], group="incorrect_true")
dnn_incorrect_pred_shap = compute_q2_mean_abs_shap(shap_vals_dnn, pred_dnn[:50000], true_dnn[:50000], group="incorrect_pred")

top_k_dnn = get_topk_feature_indices(dnn_correct_shap+dnn_incorrect_true_shap+dnn_incorrect_pred_shap, top_k=15)

# --- Plot for XGB ---
plot_q2_group_contributions(
    correct_shap=xgb_correct_shap,
    incorrect_true_shap=xgb_incorrect_true_shap,
    incorrect_pred_shap=xgb_incorrect_pred_shap,
    top_k_indices=top_k_xgb,
    feature_names=all_feature_names,
    model_name="XGB",
    save_path=os.path.join(xgb_output_dir, "q2_group_contribution.png")
)

# # --- Plot for DNN ---
# plot_q2_group_contributions(
#     correct_shap=dnn_correct_shap,
#     incorrect_true_shap=dnn_incorrect_true_shap,
#     incorrect_pred_shap=dnn_incorrect_pred_shap,
#     top_k_indices=top_k_dnn,
#     feature_names=all_feature_names,
#     model_name="DNN",
#     save_path=os.path.join(dnn_output_dir, "q2_group_contribution.png")
# )

# # --- Q3. Incorrect Prediction - Selected Misleading Features from Q2---

# feat_idx, delta_macro_mean, delta_sem_fe, delta_sem_re, per_stratum = compute_q3_misleading_metrics(
#     shap_vals_xgb, pred_xgb[:50000], true_xgb[:50000],
#     feature_indices=top_k_xgb,       # reuse the same features
# )

# plot_q3_misleading_metrics(
#     all_feature_names, feat_idx,
#     delta_macro_mean, delta_sem_fe, delta_sem_re,
#     model_name="XGB",
#     save_path=os.path.join(xgb_output_dir, "q2_misleading_vs_influence.png"),
# )

# plot_q2q3_combined(
#     # Q2
#     correct_shap=xgb_correct_shap,                # (n_classes, n_features)
#     incorrect_true_shap=xgb_incorrect_true_shap,
#     incorrect_pred_shap=xgb_incorrect_pred_shap,
#     top_k_indices=top_k_xgb,                      # your top-k from Q2
#     feature_names=all_feature_names,

#     # Q3
#     feat_idx=feat_idx,                     # from compute_q3_misleading_metrics_stratified(...)
#     delta_mean=delta_macro_mean,
#     delta_sem_fe=delta_sem_fe,
#     delta_sem_re=delta_sem_re,

#     model_name="XGB",
#     save_path=os.path.join(xgb_output_dir, "q2_q3_combined_xgb.png"),
# )

# feat_idx, delta_macro_mean, delta_sem_fe, delta_sem_re, per_stratum = compute_q3_misleading_metrics(
#     shap_vals_dnn, pred_dnn[:50000], true_dnn[:50000],
#     feature_indices=top_k_dnn,       # reuse the same features
# )

# plot_q2q3_combined(
#     # Q2
#     correct_shap=dnn_correct_shap,                # (n_classes, n_features)
#     incorrect_true_shap=dnn_incorrect_true_shap,
#     incorrect_pred_shap=dnn_incorrect_pred_shap,
#     top_k_indices=top_k_dnn,                      # your top-k from Q2
#     feature_names=all_feature_names,

#     # Q3
#     feat_idx=feat_idx,                     # from compute_q3_misleading_metrics_stratified(...)
#     delta_mean=delta_macro_mean,
#     delta_sem_fe=delta_sem_fe,
#     delta_sem_re=delta_sem_re,

#     model_name="DNN",
#     save_path=os.path.join(dnn_output_dir, "q2_q3_combined_dnn.png"),
# )



# # --- Q3-2. Incorrect Prediction - Overall Misleading Features ---

# feat_idx_all, d_mean_all, d_sem_fe_all, d_sem_re_all, per_stratum = compute_q3_misleading_metrics(
#     shap_vals_xgb, pred_xgb[:50000], true_xgb[:50000],
#     feature_indices=None,           # <- all features
# )

# # Pick Top-K most misleading features by |Δ|
# K = 20
# order = np.argsort(np.abs(d_mean_all))[-K:][::-1]      # indices into the arrays above
# feat_idx_top = feat_idx_all[order]                     # feature ids
# d_mean_top   = d_mean_all[order]
# d_fe_top    = d_sem_fe_all[order]
# d_re_top    = d_sem_re_all[order]

# # (optional) quick peek
# top_names = [all_feature_names[i] for i in feat_idx_top]
# print("XGB Top-K most misleading (by |Δ|):")
# for n, dm in zip(top_names, d_mean_top):
#     print(f"{n:>24s}  Δ={dm:+.4f} ")

# plot_q3_misleading_metrics(
#     all_feature_names,
#     feat_idx_top,
#     d_mean_top, d_fe_top, d_re_top,
#     model_name="XGB",
#     save_path=os.path.join(xgb_output_dir, "q3_top20_misleading_vs_influence.png"),
# )

# feat_idx_all, d_mean_all, d_sem_fe_all, d_sem_re_all, per_stratum = compute_q3_misleading_metrics(
#     shap_vals_dnn, pred_dnn[:50000], true_dnn[:50000],
#     feature_indices=None,           # <- all features
# )

# # Pick Top-K most misleading features by |Δ|
# K = 20
# order = np.argsort(np.abs(d_mean_all))[-K:][::-1]      # indices into the arrays above
# feat_idx_top = feat_idx_all[order]                     # feature ids
# d_mean_top   = d_mean_all[order]
# d_fe_top    = d_sem_fe_all[order]
# d_re_top    = d_sem_re_all[order]

# # (optional) quick peek
# top_names = [all_feature_names[i] for i in feat_idx_top]
# print("DNN Top-K most misleading (by |Δ|):")
# for n, dm in zip(top_names, d_mean_top):
#     print(f"{n:>24s}  Δ={dm:+.4f} ")

# plot_q3_misleading_metrics(
#     all_feature_names,
#     feat_idx_top,
#     d_mean_top, d_fe_top, d_re_top,
#     model_name="DNN",
#     save_path=os.path.join(dnn_output_dir, "q3_top20_misleading_vs_influence.png"),
# )




## --- Waterfalls Sample to Explain ---
# xgb_plot_dir = os.path.join(xgb_output_dir, "shap_waterfalls")
# dnn_plot_dir = os.path.join(dnn_output_dir, "shap_waterfalls")
# x_input_un, _ = AttackedJetDataset(test_folder)
# x_input_df = pd.DataFrame(x_input_un, columns=all_feature_names)
# sample_idx = 8  # sample to plot

# plot_all_classes_for_sample(
#         sample_idx,
#         shap_vals_xgb,
#         shap_vals_dnn,
#         expected_val_xgb,
#         expected_val_dnn,
#         x_input_df,
#         xgb_plot_dir,
#         dnn_plot_dir,
#     )


import numpy as np
import pandas as pd
from collections import Counter
import os
from xgb import AttackedJetDataset

def apply_oob_cut(X, y, bound_path, default_value=-999, default_indices=None):
    if default_indices is None:
        default_indices = [6, 7, 9, 10, 11, 12]

    print("Performing OOB cutting...")
    print(f"Original samples: {X.shape[0]}")
    
    bounds_df = pd.read_csv(bound_path)
    bounds_array = bounds_df.set_index("feature_index").to_dict(orient="index")

    valid_mask = np.ones(X.shape[0], dtype=bool)

    for feat_idx, bounds in bounds_array.items():
        feature_values = X[:, feat_idx]
        in_bounds = (feature_values >= bounds["lower_bound"]) & (feature_values <= bounds["upper_bound"])
        if feat_idx in default_indices:
            in_bounds |= (feature_values == default_value)
        valid_mask &= in_bounds

    X_cut = X[valid_mask]
    y_cut = y[valid_mask]

    print(f"Removed {np.sum(~valid_mask)} samples out of bounds.")
    class_counts = Counter(y_cut)
    for cls, count in sorted(class_counts.items()):
        print(f"  Class {cls}: {count} samples")

    return X_cut, y_cut

def save_chunks(X, y, output_dir, chunk_size=100000):
    os.makedirs(output_dir, exist_ok=True)
    total = X.shape[0]
    num_chunks = (total + chunk_size - 1) // chunk_size

    # Define feature sizes (must match your original data)
    num_global = 16
    num_cpf = 25 * 16
    num_npf = 25 * 6
    num_vtx = 5 * 12

    # Determine existing chunk count
    existing_files = sorted([f for f in os.listdir(output_dir) if f.endswith(".npz")])
    start_index = len(existing_files)

    for i in range(num_chunks):
        start = i * chunk_size
        end = min(start + chunk_size, total)

        X_chunk = X[start:end]
        y_chunk = y[start:end].reshape(-1, 1)

        # Re-split feature arrays
        global_features = X_chunk[:, :num_global]
        cpf_features = X_chunk[:, num_global:num_global+num_cpf].reshape(-1, 25, 16)
        npf_features = X_chunk[:, num_global+num_cpf:num_global+num_cpf+num_npf].reshape(-1, 25, 6)
        vtx_features = X_chunk[:, num_global+num_cpf+num_npf:num_global+num_cpf+num_npf+num_vtx].reshape(-1, 5, 12)

        # Save in the original format
        chunk_index = start_index + i
        np.savez_compressed(
            os.path.join(output_dir, f"{chunk_index}.npz"),
            global_features=global_features,
            cpf_features=cpf_features,
            npf_features=npf_features,
            vtx_features=vtx_features,
            labels=y_chunk
        )

        print(f"Saved chunk file {chunk_index} with {end - start} samples.")

# Prepare full dataset
data_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/large_5_restrict_20files/"
output_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/large_5_restrict_20files/"
input_folder = os.path.join(data_root, "train_shuffled")
bound_path = os.path.join(data_root, "train_bounds.csv")

X, y = AttackedJetDataset(input_folder)
X_cut, y_cut = apply_oob_cut(X, y, bound_path)
print(X_cut.shape, y_cut.shape)
# Save output in chunks
output_dir = os.path.join(output_root.rstrip("/"), "_OOB_test")
save_chunks(X_cut, y_cut, output_dir, chunk_size=100000)

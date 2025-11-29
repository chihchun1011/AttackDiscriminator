import numpy as np
import os
import glob
import xgboost as xgb
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from feature_names import all_feature_names
from collections import Counter

matplotlib.use('Agg')

def AttackedJetDataset(folder_path):

    print("Preparing Dataset...")
    # Lists to store loaded data
    global_features_list = []
    cpf_features_list = []
    npf_features_list = []
    vtx_features_list = []
    labels_list = []

    # Load all .npz files
    for file in sorted(glob.glob(os.path.join(folder_path, "*.npz"))):
        with np.load(file, mmap_mode='r') as data:
            global_features_list.append(data["global_features"])
            cpf_features_list.append(data["cpf_features"].reshape(len(data["global_features"]), -1))  # Flatten
            npf_features_list.append(data["npf_features"].reshape(len(data["global_features"]), -1))  # Flatten
            vtx_features_list.append(data["vtx_features"].reshape(len(data["global_features"]), -1))  # Flatten
            labels_list.append(data["labels"].reshape(-1, 1))  # Ensure labels are 2D

    # Concatenate all loaded data
    X_global = np.concatenate(global_features_list, axis=0)
    X_cpf = np.concatenate(cpf_features_list, axis=0)
    X_npf = np.concatenate(npf_features_list, axis=0)
    X_vtx = np.concatenate(vtx_features_list, axis=0)
    y = np.concatenate(labels_list, axis=0).ravel()  # Flatten labels to 1D

    # Combine all feature sets into one input matrix
    X = np.hstack([X_global, X_cpf, X_npf, X_vtx])

    print("End Preparing Dataset.")

    return X, y

if __name__ == "__main__":

    output_dir = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/output/xgb/all626_large5_restrict/"
    os.makedirs(output_dir, exist_ok=True)
    data_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/large_5_restrict_small/"
    train_folder = data_root + "train_shuffled"
    validation_folder = data_root + "validation_shuffled"
    x_train, y_train = AttackedJetDataset(train_folder)
    x_val, y_val = AttackedJetDataset(validation_folder)

    # # Load selected feature keys
    # top_features_file = os.path.join('/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/output/xgb/', "top_30_features.txt")
    # with open(top_features_file, "r") as f:
    #     top_30_feature_keys = [line.strip() for line in f.readlines()]
    # top_feature_mapping = [all_feature_names[int(k[1:])] for k in top_30_feature_keys]
    # # Convert feature keys to column indices
    # top_30_indices = [int(f[1:]) for f in top_30_feature_keys]  # Extract numerical index

    # # Select only these columns for training
    # x_train = x_train[:, top_30_indices]
    # x_val = x_val[:, top_30_indices]
    # # End of feature selection

    # Define class mapping
    # class_values = np.array([0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2])
    class_values = np.array([0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1])
    # class_values = np.array([0, 1.25, 2.5, 3.75, 5, 6.25, 7.5, 8.75, 10])
    y_train = np.searchsorted(class_values, y_train)
    y_val = np.searchsorted(class_values, y_val)

    print("train shape: ", x_train.shape, y_train.shape)
    print("validation shape: ", x_val.shape, y_val.shape)

    class_counts = Counter(y_train)
    print("class_counts: ", class_counts)
    total = sum(class_counts.values())
    class_weights = {cls: total / (len(class_counts) * count) for cls, count in class_counts.items()}
    print("class_weights: ", class_weights)
    weights = np.array([class_weights[y] for y in y_train])

    params = {
        "objective": "multi:softmax",
        "num_class": 9, 
        "max_depth": 6,
        "eta": 0.3,
        "eval_metric": ["mlogloss", "merror"],
        "device": "cuda"
    }

    evals_result = {}

    dtrain = xgb.DMatrix(x_train, label=y_train, weight=weights) # 
    dval = xgb.DMatrix(x_val, label=y_val)

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=700,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=10,  # Stop early if no improvement
        evals_result=evals_result,  
        verbose_eval=True
    )

    model.save_model(output_dir+"xgb_model.json")
    print(f"Model saved.")

    # Get feature importance from trained model
    importance = model.get_score(importance_type="gain")

    # Sort importance and extract top 30 feature keys
    importance_sorted = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    top_30_feature_keys = [k for k, v in importance_sorted[:30]]

    # Save to a file
    top_features_file = os.path.join(output_dir, "top_30_features.txt")
    with open(top_features_file, "w") as f:
        for feature in top_30_feature_keys:
            f.write(feature + "\n")

    print(f"Top 30 feature keys saved to {top_features_file}")

    # Map XGBoost feature indices (f0, f1, ...) to real feature names
    print("Feature name shape: ", len(all_feature_names))
    print("importance shape: ", len(importance))
    mapped_importance = {all_feature_names[int(k[1:])]: v for k, v in importance.items()}
    # mapped_importance = {top_feature_mapping[int(k[1:])]: v for k, v in importance.items()}

    # Convert to DataFrame for easy analysis
    importance_df = pd.DataFrame(list(mapped_importance.items()), columns=["Feature", "Importance"])
    importance_df = importance_df.sort_values(by="Importance", ascending=False)
    importance_df.to_csv(output_dir+"feature_importance.csv", index=False)
    print("Feature importance saved to feature_importance.csv")

    # Plot top 20 features
    plt.figure(figsize=(12, 6))
    plt.barh(importance_df["Feature"][:20], importance_df["Importance"][:20], color="blue")
    plt.xlabel("Feature Importance (Gain)")
    plt.ylabel("Feature Name")
    plt.title("XGBoost Feature Importance (Top 20 Features)")
    plt.gca().invert_yaxis()  # Invert y-axis for better visualization
    plt.tight_layout()
    plt.savefig(output_dir+"feature_importance.png", dpi=300)


    np.savez(
    output_dir + "training_metric.npz",
    train_mlogloss=np.array(evals_result["train"]["mlogloss"]),
    val_mlogloss=np.array(evals_result["val"]["mlogloss"]),
    train_merror=np.array(evals_result["train"]["merror"]),
    val_merror=np.array(evals_result["val"]["merror"])
    )


import numpy as np
import os
import glob
import xgboost as xgb
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
from feature_names import all_feature_names
from collections import Counter
from xgb import AttackedJetDataset

matplotlib.use('Agg')

if __name__ == "__main__":

    output_dir = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/output/xgb/all626_large5_restrict_reg/"
    os.makedirs(output_dir, exist_ok=True)
    data_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/large_5_restrict_small/"
    train_folder = data_root + "train_shuffled"
    validation_folder = data_root + "validation_shuffled"
    x_train, y_train = AttackedJetDataset(train_folder)
    x_val, y_val = AttackedJetDataset(validation_folder)

    print("train shape: ", x_train.shape, y_train.shape)
    print("validation shape: ", x_val.shape, y_val.shape)

    # class_counts = Counter(y_train)
    # print("class_counts: ", class_counts)
    # total = sum(class_counts.values())
    # class_weights = {cls: total / (len(class_counts) * count) for cls, count in class_counts.items()}
    # print("class_weights: ", class_weights)
    # weights = np.array([class_weights[y] for y in y_train])

    params = {
    "objective": "reg:squarederror", 
    "max_depth": 6,
    "eta": 0.3,
    "eval_metric": "rmse",            # or "mae"
    "device": "cuda"
    }

    evals_result = {}

    dtrain = xgb.DMatrix(x_train, label=y_train) 
    dval = xgb.DMatrix(x_val, label=y_val)

    model = xgb.train(
        params,
        dtrain,
        num_boost_round=700,
        evals=[(dtrain, "train"), (dval, "val")],
        early_stopping_rounds=5,  # Stop early if no improvement
        evals_result=evals_result,  
        verbose_eval=True
    )

    model.save_model(output_dir+"xgb_regressor.json")
    print(f"Model saved.")

    # Get feature importance from trained model
    importance = model.get_score(importance_type="gain")

    # save top 30 feature keys
    importance_sorted = sorted(importance.items(), key=lambda x: x[1], reverse=True)
    top_30_feature_keys = [k for k, v in importance_sorted[:30]]
    top_features_file = os.path.join(output_dir, "T30_regressor.txt")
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
    plt.savefig(output_dir+"T20_regressor.png", dpi=300)

    epochs = len(evals_result["train"]["rmse"])
    x_axis = range(epochs)
    train_rmse = evals_result["train"]["rmse"]
    val_rmse = evals_result["val"]["rmse"]

    plt.figure(figsize=(6, 5))
    plt.plot(x_axis, train_rmse, label="Train RMSE")
    plt.plot(x_axis, val_rmse, label="Val RMSE")
    plt.xlabel("Boosting Rounds")
    plt.ylabel("RMSE")
    plt.title("XGBoost Regressor Learning Curve (RMSE)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir + "xgb_regression_curve.png", dpi=300)



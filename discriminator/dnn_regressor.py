import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
from dnn import compute_feature_stats 

class AttackedJetRegressionDataset(Dataset):
    def __init__(self, folder_path, means=None, stds=None):
        self.file_paths = sorted(glob.glob(os.path.join(folder_path, "*.npz")))
        self.means = means
        self.stds = stds
        self.samples_per_file = []
        for file in self.file_paths:
            with np.load(file, mmap_mode='r') as data:
                self.samples_per_file.append(len(data["labels"]))
        self.cumulative_samples = np.cumsum([0] + self.samples_per_file)
        self.total_samples = self.cumulative_samples[-1]
        self.cached_file_idx = None
        self.cached_data = None

    def __len__(self):
        return self.total_samples

    def load_file(self, file_idx):
        if self.cached_file_idx != file_idx:
            file_path = self.file_paths[file_idx]
            with np.load(file_path, mmap_mode='r') as data:
                self.cached_data = {key: data[key][:] for key in data}
            self.cached_file_idx = file_idx

    def __getitem__(self, idx):
        file_idx = np.searchsorted(self.cumulative_samples, idx, side='right') - 1
        local_idx = idx - self.cumulative_samples[file_idx]
        self.load_file(file_idx)

        global_feat = self.cached_data["global_features"][local_idx].flatten()
        cpf_feat = self.cached_data["cpf_features"][local_idx].flatten()
        npf_feat = self.cached_data["npf_features"][local_idx].flatten()
        vtx_feat = self.cached_data["vtx_features"][local_idx].flatten()
        feature_array = np.concatenate([global_feat, cpf_feat, npf_feat, vtx_feat])
        if self.means is not None and self.stds is not None:
            feature_array = (feature_array - self.means) / self.stds

        features_tensor = torch.tensor(feature_array, dtype=torch.float32)
        label = torch.tensor(self.cached_data["labels"][local_idx], dtype=torch.float32)  # <--- regression

        return features_tensor, label

class SimpleJetRegressor(nn.Module):
    def __init__(self):
        super(SimpleJetRegressor, self).__init__()
        dimension = 626
        self.dropout = nn.Dropout(p=0.3)
        self.fc1 = nn.Linear(dimension, 768)
        self.bn1 = nn.BatchNorm1d(768)
        self.fc2 = nn.Linear(768, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.fc4 = nn.Linear(128, 64)
        self.bn4 = nn.BatchNorm1d(64)
        self.fc_out = nn.Linear(64, 1)  # <--- output a single value

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.bn1(x)
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.bn2(x)
        x = self.dropout(x)
        x = F.relu(self.fc3(x))
        x = self.bn3(x)
        x = self.dropout(x)
        x = F.relu(self.fc4(x))
        x = self.bn4(x)
        x = self.dropout(x)
        return self.fc_out(x)

if __name__ == "__main__":

    # Define dataset paths
    data_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/large_5_restrict_20files/"
    train_folder = data_root+"train_shuffled"
    # train_folder = data_root+"_OOB"
    validation_folder = data_root+"validation_shuffled"

    # Model saving path
    output_dir = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/output/dnn/a626_large5_restrict_20files_reg/"
    os.makedirs(output_dir, exist_ok=True)
    best_model_path = output_dir+"best_regressor.pth"
    # Path to store feature stats
    stats_path = os.path.join(train_folder, "stat/feature_stats.npz")
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    metrics_path = os.path.join(output_dir, "regression_metrics.npz")

    # Check for saved stats
    if os.path.exists(stats_path):
        print(f"Loading feature stats from {stats_path}")
        stats = np.load(stats_path)
        means, stds = stats["means"], stats["stds"]
    else:
        print("Computing and saving new feature stats...")
        raw_train_dataset = AttackedJetRegressionDataset(train_folder)
        means, stds = compute_feature_stats(raw_train_dataset)
        np.savez(stats_path, means=means, stds=stds)
        print(f"Saved feature stats to {stats_path}")

    # Create dataset objects
    train_dataset = AttackedJetRegressionDataset(train_folder, means=means, stds=stds)
    val_dataset = AttackedJetRegressionDataset(validation_folder, means=means, stds=stds)

    # Create DataLoaders (now batch size is by datapoints)
    batch_size = 512  # Number of datapoints per batch
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # Model, optimizer, and scheduler setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleJetRegressor().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5, min_lr=1e-5, verbose=True)

    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")  
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    # Load from checkpoint if available
    if os.path.exists(best_model_path):
        print(f"Found existing model at {best_model_path}, loading for continued training...")
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        start_epoch = checkpoint.get("epoch", 0)
        patience_counter = checkpoint.get("patience_counter", 0)
        print(f"Resumed from epoch {start_epoch}, best_val_loss = {best_val_loss:.4f}")

        if os.path.exists(metrics_path):
            print(f"Loading existing training metrics from {metrics_path}")
            metrics = np.load(metrics_path)
            train_losses = list(metrics["train_losses"])
            val_losses   = list(metrics["val_losses"])
    else:
        print("No saved model found, starting from scratch.")
        model.apply(init_weights)
        start_epoch = 0
        best_val_loss = float("inf")
        patience_counter = 0
        train_losses = []
        val_losses = []

    # Training loop
    patience = 10
    num_epochs = 300

    for epoch in range(start_epoch, num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")

        # --------------------- Training --------------------- #
        model.train()
        train_loss = 0.0
        train_bar = tqdm(train_loader, desc=f"Training", leave=False)

        for batch_idx, (data, targets) in enumerate(train_bar):
            inputs = data.to(device)
            targets = targets.to(device).float().squeeze(1)

            optimizer.zero_grad()
            outputs = model(inputs).squeeze(1) # modify, if bug
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_bar.set_postfix(loss=loss.item())

        train_loss /= len(train_loader)

        # --------------------- Validation --------------------- #
        model.eval()
        val_loss = 0.0
        val_bar = tqdm(val_loader, desc=f"Validation", leave=False)

        with torch.no_grad():
            for batch_idx, (data, targets) in enumerate(val_bar):
                inputs = data.to(device)
                targets = targets.to(device).float().squeeze(1)

                outputs = model(inputs).squeeze(1)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
                val_bar.set_postfix(loss=loss.item())

        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Val Loss:   {val_loss:.4f}")

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # --------------------- Checkpointing --------------------- #
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "patience_counter": patience_counter
            }, best_model_path)
            print(f"Best model saved with Val Loss: {best_val_loss:.4f}")
        else:
            patience_counter += 1
            print(f"Early stopping counter: {patience_counter}/{patience}")

        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

    # Save final metrics
    np.savez(metrics_path,
             train_losses=train_losses,
             val_losses=val_losses)

    print("Training complete!")
    print(f"Best Validation Loss: {best_val_loss:.4f} (Model saved at {best_model_path})")
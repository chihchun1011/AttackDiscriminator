import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm
import itertools

def compute_feature_stats(dataset):
    print("Computing feature-wise mean and std...")
    loader = DataLoader(dataset, batch_size=4096, shuffle=False, num_workers=4)
    feature_sums = None
    feature_sq_sums = None
    total_samples = 0

    for batch, _ in tqdm(loader):
        batch = batch.numpy()
        if feature_sums is None:
            feature_sums = np.sum(batch, axis=0)
            feature_sq_sums = np.sum(batch**2, axis=0)
        else:
            feature_sums += np.sum(batch, axis=0)
            feature_sq_sums += np.sum(batch**2, axis=0)
        total_samples += batch.shape[0]

    means = feature_sums / total_samples
    stds = np.sqrt(feature_sq_sums / total_samples - means**2)
    stds[stds == 0] = 1.0  # Avoid division by zero
    return means, stds

class AttackedJetDataset(Dataset):
    def __init__(self, folder_path, means=None, stds=None):
        """
        Dataset that loads .npz files lazily and allows indexing datapoints instead of whole files.
        """
        # print(f"Initializing dataset from: {folder_path}")
        self.file_paths = sorted(glob.glob(os.path.join(folder_path, "*.npz")))
        # print(self.file_paths)
        # self.logits_paths = sorted(glob.glob(os.path.join(folder_path+"_logits", "*.npz")))
        # Define class mapping
        self.class_values = np.array([0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0])
        self.means = means
        self.stds = stds
        
        # Store number of samples per file to enable proper indexing
        self.samples_per_file = []
        for file in self.file_paths:
            with np.load(file, mmap_mode='r') as data:
                self.samples_per_file.append(len(data["labels"]))
        
        self.cumulative_samples = np.cumsum([0] + self.samples_per_file)  # Start from 0 for indexing
        self.total_samples = self.cumulative_samples[-1]
        
        print(f"Total samples: {self.total_samples} across {len(self.file_paths)} files.")

        # Cache: Store currently loaded file
        self.cached_file_idx = None
        self.cached_data = None


    def __len__(self):
        """Return total number of datapoints, not files."""
        return self.total_samples

    def load_file(self, file_idx):
        """Load the file into cache if it's not already cached."""
        if self.cached_file_idx != file_idx:  # Load only if different from current cache
            file_path = self.file_paths[file_idx]
            # logit_path = self.logits_paths[file_idx]
            with np.load(file_path, mmap_mode='r') as data:
                self.cached_data = {key: data[key][:] for key in data}  # Load entire file into RAM

            # with np.load(logit_path, mmap_mode='r') as data:
            #     self.cached_data["logits"] = data["arr_0"]  # Load entire file into RAM

            self.cached_file_idx = file_idx  # Update cache index

    def __getitem__(self, idx):
        """
        Efficiently locate which file contains the requested index and return the datapoint.
        """
        # Find corresponding file and index within the file
        file_idx = np.searchsorted(self.cumulative_samples, idx, side='right') - 1
        local_idx = idx - self.cumulative_samples[file_idx]  # Local index within file
        
        # Load full file if not already in memory
        self.load_file(file_idx)

        # Get and flatten all features (no selection)
        global_feat = self.cached_data["global_features"][local_idx].flatten()
        cpf_feat = self.cached_data["cpf_features"][local_idx].flatten()
        npf_feat = self.cached_data["npf_features"][local_idx].flatten()
        vtx_feat = self.cached_data["vtx_features"][local_idx].flatten()

        feature_array = np.concatenate([global_feat, cpf_feat, npf_feat, vtx_feat])
        # Normalize
        if self.means is not None and self.stds is not None:
            feature_array = (feature_array - self.means) / self.stds
        features_tensor = torch.tensor(feature_array, dtype=torch.float32)

        label = torch.tensor(np.searchsorted(self.class_values, self.cached_data["labels"][local_idx]), dtype=torch.long)

        return features_tensor, label


class SimpleJetClassifier(nn.Module):
    def __init__(self, num_classes=9):
        super(SimpleJetClassifier, self).__init__()

        dimension = 626 # a626ip
        self.dropout = nn.Dropout(p=0.2)
        self.fc1 = nn.Linear(dimension, 768)
        self.bn1 = nn.BatchNorm1d(768)
        self.fc2 = nn.Linear(768, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.fc3 = nn.Linear(256, 128)
        self.bn3 = nn.BatchNorm1d(128)
        self.fc4 = nn.Linear(128, 64)
        self.bn4 = nn.BatchNorm1d(64)
        self.fc_out = nn.Linear(64, num_classes)

        # dimension = 626 # oob
        # self.dropout = nn.Dropout(p=0.3)
        # self.fc1 = nn.Linear(dimension, 768)
        # self.bn1 = nn.BatchNorm1d(768)
        # self.fc2 = nn.Linear(768, 256)
        # self.bn2 = nn.BatchNorm1d(256)
        # self.fc3 = nn.Linear(256, 128)
        # self.bn3 = nn.BatchNorm1d(128)
        # self.fc4 = nn.Linear(128, 64)
        # self.bn4 = nn.BatchNorm1d(64)
        # self.fc_out = nn.Linear(64, num_classes)

    def forward(self, x):

        # ori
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

        x = self.fc_out(x)  # Output layer (logits)

        # #oob
        # x = F.relu(self.fc1(x))
        # x = self.bn1(x)
        # x = self.dropout(x) 
        # x = F.relu(self.fc2(x))
        # x = self.bn2(x)
        # x = self.dropout(x)
        # x = F.relu(self.fc3(x))
        # x = self.bn3(x)
        # x = self.dropout(x)

        # x = F.relu(self.fc4(x))
        # x = self.bn4(x)
        # x = self.dropout(x)

        # x = self.fc_out(x)  # Output layer (logits)
        return x  

if __name__ == "__main__":
    # Define dataset paths
    data_root = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/large_5_restrict_20files/"
    train_folder = data_root+"train_shuffled"
    # train_folder = data_root+"_OOB"
    validation_folder = data_root+"validation_shuffled"

    # Model saving path
    output_dir = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/output/dnn/a626_large5_restrict_20files_oob/"
    os.makedirs(output_dir, exist_ok=True)
    best_model_path = output_dir+"best_jet_model.pth"
    # Path to store feature stats
    stats_path = os.path.join(train_folder, "stat/feature_stats.npz")
    os.makedirs(os.path.dirname(stats_path), exist_ok=True)
    metrics_path = os.path.join(output_dir, "training_metrics.npz")

    # Check for saved stats
    if os.path.exists(stats_path):
        print(f"Loading feature stats from {stats_path}")
        stats = np.load(stats_path)
        means, stds = stats["means"], stats["stds"]
    else:
        print("Computing and saving new feature stats...")
        raw_train_dataset = AttackedJetDataset(train_folder)
        means, stds = compute_feature_stats(raw_train_dataset)
        np.savez(stats_path, means=means, stds=stds)
        print(f"Saved feature stats to {stats_path}")

    # Create dataset objects
    train_dataset = AttackedJetDataset(train_folder, means=means, stds=stds)
    val_dataset = AttackedJetDataset(validation_folder, means=means, stds=stds)

    # Create DataLoaders (now batch size is by datapoints)
    batch_size = 512  # Number of datapoints per batch
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)

    # Define the model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SimpleJetClassifier(num_classes=9).to(device)
    # # handle class imbalance
    # class_ratios = np.array([100, 12.5, 8.2, 5.8, 4.3, 3.3, 2.5, 2.0, 1.6])
    # class_weights = 1.0 / class_ratios
    # class_weights = class_weights / class_weights.sum() 
    # class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    # # Loss function and optimizer
    # criterion = nn.CrossEntropyLoss(weight=class_weights_tensor, label_smoothing=0.1)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.2)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5, min_lr=1e-5, verbose=True)

    def init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")  
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    if os.path.exists(best_model_path):
        print(f"Found existing model at {best_model_path}, loading for continued training...")
        checkpoint = torch.load(best_model_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        best_val_acc = checkpoint.get("best_val_acc", 0.0)
        start_epoch = checkpoint.get("epoch", 0)
        patience_counter = checkpoint.get("patience_counter", 0)
        print(f"Resumed from epoch {start_epoch}, best_val_acc = {best_val_acc:.4f}")

        if os.path.exists(metrics_path):
            print(f"Loading existing training metrics from {metrics_path}")
            metrics = np.load(metrics_path)
            train_losses = list(metrics["train_losses"])
            train_acces  = list(metrics["train_acces"])
            val_losses   = list(metrics["val_losses"])
            val_acces    = list(metrics["val_acces"])
    else:
        print("No saved model found, starting from scratch.")
        model.apply(init_weights)
        start_epoch = 0
        best_val_acc = 0.0
        patience_counter = 0
        train_losses = []
        train_acces = []
        val_losses = []
        val_acces = []

    # Early stopping parameters
    patience = 10 
    num_epochs = 300

    for epoch in range(start_epoch, num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")

        ## --------------------- Training --------------------- ##
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0

        train_bar = tqdm(train_loader, desc=f"Training", leave=False)
        
        for batch_idx, (data, labels) in enumerate(train_bar):
        
            inputs = data.to(device)
            labels = labels.to(device).squeeze()

            # Forward pass
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # Backward pass & optimization
            loss.backward()
            optimizer.step()

            # Compute accuracy
            _, preds = torch.max(torch.softmax(outputs, dim=1), dim=1)
            correct = (preds == labels).sum().item()
            correct_train += correct
            total_train += labels.size(0)

            # Update progress bar
            train_loss += loss.item()
            train_bar.set_postfix(loss=loss.item(), acc= correct / labels.size(0))

        train_acc = correct_train / total_train
        train_loss /= len(train_loader)

        ## --------------------- Validation --------------------- ##
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0

        val_bar = tqdm(val_loader, desc=f"Validation", leave=False)

        with torch.no_grad():
            for batch_idx, (data, labels) in enumerate(val_bar):
            
                inputs = data.to(device)
                labels = labels.to(device).squeeze()


                outputs = model(inputs)
                loss = criterion(outputs, labels)

                _, preds = torch.max(outputs, dim=1)
                correct = (preds == labels).sum().item()
                correct_val += correct
                total_val += labels.size(0)
                val_loss += loss.item()

                val_bar.set_postfix(loss=loss.item(), acc= correct / labels.size(0))

        val_acc = correct_val / total_val
        val_loss /= len(val_loader)
        scheduler.step(val_loss)

        ## --------------------- Logging & Early Stopping --------------------- ##
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}")
        print(f"Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}")

        train_losses.append(train_loss)
        train_acces.append(train_acc)
        val_losses.append(val_loss)
        val_acces.append(val_acc)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            torch.save({
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "best_val_acc": best_val_acc,
                "patience_counter": patience_counter
            }, best_model_path)
            print(f"Best model saved with Val Acc: {best_val_acc:.2f}")
        else:
            patience_counter += 1
            print(f"Early stopping counter: {patience_counter}/{patience}")

        # Check early stopping
        if patience_counter >= patience:
            print("Early stopping triggered.")
            break

    np.savez(metrics_path, 
             train_losses=train_losses,
             train_acces=train_acces,
             val_losses=val_losses,
             val_acces=val_acces)

    print("Training complete!")
    print(f"Best Validation Accuracy: {best_val_acc:.2f} (Model saved at {best_model_path})")



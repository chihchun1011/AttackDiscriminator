import numpy as np
import os
import glob
import math

# Set your dataset folder path
dataset_folder = "/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/large_5_restrict_50files/train"
output_folder = dataset_folder+"_shuffled"
os.makedirs(output_folder, exist_ok=True)  

# Define lists to store data
global_features_list = []
cpf_features_list = []
npf_features_list = []
vtx_features_list = []
labels_list = []

# Target labels
# target_labels = [round(i * 0.025, 3) for i in range(9)]
# target_labels = [round(i * 0.025 + 0.012, 3) for i in range(9)]
# target_labels = [round(i * 1.25, 3) for i in range(9)]
target_labels = [round(i * 0.125, 3) for i in range(9)]
print(target_labels)
target_folders = set(f"{x:.3f}" for x in target_labels)
# print(target_folders)

# Read all .npz files
for class_folder in sorted(os.listdir(dataset_folder)):  # Iterate over class folders

    if class_folder not in target_folders:
        continue  # skip folders you don't want

    class_path = os.path.join(dataset_folder, class_folder)
    print("processing file ", class_path)
    if os.path.isdir(class_path):
        label = float(class_folder)  # Convert folder name to float label (0.0, 0.025, ..., 0.2)
        
        for file in glob.glob(os.path.join(class_path, "*.npz")):
            with np.load(file, mmap_mode='r') as data:
                global_features = np.concatenate(
                    [data["global_features"], data["truth"].reshape(-1, 1)],
                    axis=1
                )
                # print("global_features shape: ", global_features.shape)
                global_features_list.append(global_features)
                cpf_features_list.append(data["cpf_features"])
                npf_features_list.append(data["npf_features"])
                vtx_features_list.append(data["vtx_features"])
                
                # Create a label array of shape (n, 1) with the same label
                labels = np.full((data["global_features"].shape[0], 1), label)
                # print("labels shape: ", labels.shape)
                # print(labels)
                labels_list.append(labels)

# Concatenate all loaded data
global_features = np.concatenate(global_features_list, axis=0)
# print("global_features shape: ", global_features.shape)
cpf_features = np.concatenate(cpf_features_list, axis=0)
npf_features = np.concatenate(npf_features_list, axis=0)
vtx_features = np.concatenate(vtx_features_list, axis=0)
labels = np.concatenate(labels_list, axis=0)  # Labels matching shape (n,1)
# print("label shape: ", labels.shape)
# print(labels)
# Shuffle indices
num_samples = global_features.shape[0]
shuffle_indices = np.random.permutation(num_samples)
# print(shuffle_indices)
# Apply shuffle
global_features = global_features[shuffle_indices]
cpf_features = cpf_features[shuffle_indices]
npf_features = npf_features[shuffle_indices]
vtx_features = vtx_features[shuffle_indices]
labels = labels[shuffle_indices]

batch_size = int(1e5)
num_batches = math.ceil(num_samples / batch_size)

# Save shuffled dataset in multiple files
for i in range(num_batches):
    start_idx = i * batch_size
    end_idx = min((i + 1) * batch_size, num_samples)

    output_file = os.path.join(output_folder, f"{i+1}.npz")
    np.savez_compressed(output_file,
                        global_features=global_features[start_idx:end_idx], 
                        cpf_features=cpf_features[start_idx:end_idx], 
                        npf_features=npf_features[start_idx:end_idx], 
                        vtx_features=vtx_features[start_idx:end_idx], 
                        labels=labels[start_idx:end_idx])

    print(f"Saved {output_file} with {end_idx - start_idx} samples.")

print("Shuffling and saving completed.")

import os
import shutil

# Define source and destination directories
root = '/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/data/'
src_root = os.path.join(root, 'train_large50_restrict')
dst_root = os.path.join(root, 'train_large50_restrict_gigasmall')
os.makedirs(dst_root, exist_ok=True)

# Loop over each subdirectory in the source root
for subdir in sorted(os.listdir(src_root)):
    src_subdir = os.path.join(src_root, subdir)
    dst_subdir = os.path.join(dst_root, subdir)
    
    # Ensure it's a directory
    if not os.path.isdir(src_subdir):
        continue

    # Create the corresponding subdirectory in the destination
    os.makedirs(dst_subdir, exist_ok=True)

    # List of files to copy
    files_to_copy = ['0.npz','1.npz']
    for filename in files_to_copy:
        src_file = os.path.join(src_subdir, filename)
        dst_file = os.path.join(dst_subdir, filename)

        # Copy if file exists
        if os.path.isfile(src_file):
            shutil.copy2(src_file, dst_file)
            print(f"Copied {src_file} -> {dst_file}")
        else:
            print(f"Warning: {src_file} does not exist.")

print("Done.")

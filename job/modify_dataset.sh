#!/bin/bash

# Define the base directory
TRAIN_DIR="/net/data_cms3a-2/ckuo/DeepJet/FGSM_50/train_gigasmall"

# Iterate through each subdirectory inside the train directory
for subdir in "$TRAIN_DIR"/*/; do
    if [ -d "$subdir" ]; then
        echo "Processing directory: $subdir"

        # Ensure we correctly find files matching pattern "file*.npz"
        for file in "$subdir"*.npz; do
            # Check if files exist before processing
            if [ ! -e "$file" ]; then
                echo "No matching files in $subdir"
                break
            fi

            # Extract the filename
            filename=$(basename -- "$file")

            # Extract the number N from the filename (handling both integers and decimals)
            num=$(echo "$filename" | sed -E 's/([0-9]+)\.npz/\1/')
            
            # Check if the extracted number is a valid integer and greater than 2
            if [[ "$num" =~ ^[0-9]+$ ]] && [ "$num" -gt 2 ]; then
                echo "Deleting: $file"
                rm "$file"
            fi
        done
    fi
done

echo "Cleanup complete."

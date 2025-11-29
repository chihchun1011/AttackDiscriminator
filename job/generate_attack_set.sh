#!/bin/bash
# law run DatasetConstructorTask --config ai_safety_130X --dataset-version full_sm_chunk --filelist filelists/ai_safety_130X.txt --coffea-worker 10 --chunk-size 50000

# law run EpsilonTask --config mod_offline_run3 --dataset-version xai_small_test --filelist filelists/ParT_xai_testset.txt --test-attack-restrict-impact 0.2 

# law run TrainingTask --training-version get_attack_dataset_e50 --dataset-version full_set --config ai_safety_130X --model-name DeepJet --epochs 50 --attack nominal

law run InferenceTask --config ai_safety_130X --dataset-version full_set --epochs 50 --model-name DeepJet --test-dataset-version train_set_50 --training-version get_attack_dataset_e50 --test-attack nominal --test-attack-individual-factors True 
 

# Base command
base_command="law run InferenceTask --training-version get_attack_dataset_e50 --dataset-version full_set --config ai_safety_130X --model-name DeepJet --epochs 50 --test-dataset-version train_set_50 --test-attack pgd --test-attack-restrict-impact 0.2 --test-attack-iterations 1 --test-attack-individual-factors True"

# Generate magnitudes from 0.0 to 0.2 in steps of 0.025
for magnitude in $(seq 0.125 0.125 1); do
    echo "Running command with attack-magnitude=$magnitude"
    $base_command --test-attack-magnitude $magnitude
done


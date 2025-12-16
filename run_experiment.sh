#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

echo "[*] Configuring environment..."
# Patch the environment script to avoid conda/module errors in Colab environments
sed -i '/conda/s/^/#/' main_prod_env.sh
sed -i '/module/s/^/#/' main_prod_env.sh

echo "[*] Step 1: Collecting Model Responses..."
# Run inference on the pruned dataset
# Model: XGLM-564M, Language: Japanese
bash main_prod_env.sh "xglm-564M compute_responses Language ja 2000 on_p50 expertise_limited_2000_both"

echo "[*] Step 2: Computing Neuron Expertise..."
# Calculate Average Precision (AP) scores for neurons
bash main_prod_env.sh "xglm-564M compute_expertise Language ja 2000 on_p50 expertise_limited_2000_both"

echo "[*] Experiment pipeline finished successfully."

# Replication: Language-Specific Neurons in XGLM

This repository contains the code to replicate the analysis of language-specific neurons in **XGLM-564M (Japanese)**. This experiment verifies the hypothesis that language processing in LLMs is modular and concentrated in specific layers (U-shaped distribution).

## Project Structure

* `preprocess.py`: Prepares the dataset by restoring original data and pruning it to 500 samples (250 positive / 250 negative) to optimize memory usage on T4 GPUs.
* `run_experiment.sh`: A shell script that configures the environment and executes the inference and expertise computation pipelines.
* `plot_results.py`: Visualizes the layer-wise distribution of the top 50 language-specific neurons.

## How to Run

1.  **Pre-process Data**:
    ```bash
    python preprocess.py
    ```

2.  **Run Experiment**:
    ```bash
    bash run_experiment.sh
    ```

3.  **Generate Plot**:
    ```bash
    python plot_results.py
    ```

## Results

The generated `neuron_distribution.png` confirms that language-specific neurons are predominantly located in the **shallow layers (0-5)** and **deep layers (19-23)**, consistent with findings in recent interpretability research.

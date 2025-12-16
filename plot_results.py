import pandas as pd
import matplotlib.pyplot as plt
import glob
import seaborn as sns
import re
import os

# Configuration
TOP_N = 50

def get_layer_number(text):
    """Extracts the integer layer number from the neuron identifier string."""
    match = re.search(r'layers\.(\d+)\.', str(text))
    if match:
        return int(match.group(1))
    return -1

def main():
    sns.set_theme(style="whitegrid")
    
    print("[*] Searching for result CSV files...")
    # Recursively find the expertise csv in any subdirectory
    csv_files = glob.glob('**/*expertise*.csv', recursive=True)
    
    if not csv_files:
        print("[-] Error: No result CSV found. Please ensure run_experiment.sh completed successfully.")
        return

    csv_path = csv_files[0]
    print(f"[*] Loading data from: {csv_path}")
    df = pd.read_csv(csv_path)

    # Process Data
    df['LayerNum'] = df['layer'].apply(get_layer_number)
    
    # Select Top N neurons based on Average Precision (AP)
    top_neurons = df.sort_values(by='ap', ascending=False).head(TOP_N)
    
    # Plotting
    plt.figure(figsize=(12, 6))
    
    sns.histplot(
        data=top_neurons, 
        x='LayerNum', 
        bins=24, 
        binrange=(0, 24), 
        color='#1f77b4', 
        edgecolor='black', 
        alpha=0.9
    )
    
    # Styling and Annotations
    plt.title('Distribution of Japanese-Specific Neurons (Replication)', fontsize=16, fontweight='bold')
    plt.xlabel('Layer Depth (0 = Input, 23 = Output)', fontsize=14)
    plt.ylabel('Count of Neurons', fontsize=14)
    
    # Ensure X-axis shows integer ticks for all layers
    plt.xticks(range(0, 24))
    
    # Adjust limits to show the last bar completely
    plt.xlim(-0.5, 24.5)
    plt.grid(axis='y', alpha=0.3)

    # Highlight Syntax (Shallow) and Generation (Deep) regions
    plt.axvspan(-0.5, 5.5, color='red', alpha=0.1, label='Shallow Layers (Syntax)')
    plt.axvspan(18.5, 24.5, color='green', alpha=0.1, label='Deep Layers (Output)')
    plt.legend(loc='upper center')

    plt.tight_layout()
    
    # Save output
    output_filename = 'neuron_distribution.png'
    plt.savefig(output_filename, dpi=300)
    print(f"[*] Plot saved successfully as {output_filename}")
    plt.show()

if __name__ == "__main__":
    main()

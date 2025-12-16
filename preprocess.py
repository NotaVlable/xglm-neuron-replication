import json
import os
import subprocess
import shutil

# Configuration
TARGET_FILE = 'assets/Language/sense/ja.json'
SAMPLE_SIZE = 250  # 250 Positive + 250 Negative = 500 Total

def run_command(command):
    """Executes a shell command and raises error on failure."""
    subprocess.run(command, shell=True, check=True)

def main():
    print(f"[*] Starting data preprocessing for {TARGET_FILE}...")

    # 1. Restore original dataset from git to ensure a clean state
    if os.path.exists('.git'):
        try:
            run_command(f"git checkout {TARGET_FILE}")
        except subprocess.CalledProcessError:
            print("[!] Warning: Git checkout failed. Proceeding with existing file.")

    # 2. Load dataset
    if not os.path.exists(TARGET_FILE):
        raise FileNotFoundError(f"{TARGET_FILE} not found. Please check the path.")

    with open(TARGET_FILE, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 3. Prune dataset to prevent OOM on T4 GPUs
    pos_list = data['sentences'].get('positive', [])
    neg_list = data['sentences'].get('negative', [])
    
    # Slice to target sample size
    data['sentences']['positive'] = pos_list[:SAMPLE_SIZE]
    data['sentences']['negative'] = neg_list[:SAMPLE_SIZE]

    # 4. Save pruned dataset
    with open(TARGET_FILE, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    total_samples = len(data['sentences']['positive']) + len(data['sentences']['negative'])
    print(f"[*] Dataset pruned successfully. Total samples: {total_samples}")

    # 5. Force clean all cache directories (outputs and default dump paths)
    dirs_to_clean = ['outputs', 'set_appropriate_path_2']
    for d in dirs_to_clean:
        if os.path.exists(d):
            shutil.rmtree(d)
            print(f"    - Removed cache directory: {d}")
            
    # Deep clean specific subdirectories
    run_command("find . -type d -name 'responses' -exec rm -rf {} +")
    run_command("find . -type d -name 'expertise' -exec rm -rf {} +")
    
    print("[*] Preprocessing complete. Ready for inference.")

if __name__ == "__main__":
    main()

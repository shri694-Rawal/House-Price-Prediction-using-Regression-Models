#!/usr/bin/env python3
"""
Run all notebooks in sequence to complete the project pipeline.
"""
import subprocess
import sys
import os

def run_script(script_name):
    print(f"Running {script_name}...")
    result = subprocess.run([sys.executable, script_name], cwd=os.getcwd())
    if result.returncode != 0:
        print(f"Error in {script_name}")
        sys.exit(1)

if __name__ == "__main__":
    # Set PYTHONPATH
    os.environ['PYTHONPATH'] = '.'

    scripts = [
        'notebooks/01_data_generation.py',
        'notebooks/02_ingest.py',
        'notebooks/03_eda.py',
        'notebooks/04_train_baselines.py',
        'notebooks/05_tune_optuna.py',
        'notebooks/06_evaluate.py'
    ]

    for script in scripts:
        run_script(script)

    print("All scripts completed successfully!")
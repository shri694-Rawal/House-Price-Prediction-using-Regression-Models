# main.py
# Run this to execute the full pipeline
import subprocess
import sys

def run_script(script):
    subprocess.run([sys.executable, script])

# Generate data
run_script('notebooks/01_data_generation.py')

# Ingest
run_script('notebooks/02_ingest.py')

# EDA
run_script('notebooks/03_eda.py')

# Train baselines
run_script('notebooks/04_train_baselines.py')

# Tune and save model
run_script('notebooks/05_tune_optuna.py')

# Evaluate
run_script('notebooks/06_evaluate.py')

print("Pipeline completed. Model saved in models/")
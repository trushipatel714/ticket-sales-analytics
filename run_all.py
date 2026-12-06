"""Run the whole pipeline: generate -> clean -> EDA -> predict."""

import subprocess
import sys

STEPS = ["src/generate_data.py", "src/clean_data.py", "src/eda.py", "src/predict.py"]

for step in STEPS:
    print(f"\n=== {step} ===")
    subprocess.run([sys.executable, step], check=True)

print("\nDone. See the results/ folder for charts and summaries.")

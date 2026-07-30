"""
============================================================================
Master Execution Script for HPC Runtime Prediction & Energy Optimization
============================================================================
Runs all four experimental scripts in sequential order:
  1. hpc_eagle_v2.py             (Main ML pipeline & energy optimization)
  2. hpc_fixes.py                (5-fold CV & ablation study)
  3. hpc_q2_upgrades.py           (Temporal split, HistGB, MLP & Bootstrap CI)
  4. hpc_reviewer_experiments.py (User-median baseline & temporal ablation)
============================================================================
"""

import os
import sys
import time
import subprocess

SCRIPTS = [
    ("1/4", "hpc_eagle_v2.py", "Main ML Pipeline & Energy Optimization"),
    ("2/4", "hpc_fixes.py", "5-fold Cross-Validation & Baseline Ablation"),
    ("3/4", "hpc_q2_upgrades.py", "Temporal Split, HistGB, MLP & Bootstrap CI"),
    ("4/4", "hpc_reviewer_experiments.py", "User-Median Baseline & Temporal Ablation"),
]

def main():
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8')
        except Exception:
            pass
    parquet_path = sys.argv[1] if len(sys.argv) > 1 else "eagle_data.parquet"

    print("=" * 70)
    print("HPC RUNTIME PREDICTION & ENERGY OPTIMIZATION - COMPLETE SUITE")
    print("=" * 70)

    if not os.path.exists(parquet_path):
        print(f"\n[ERROR] Parquet file '{parquet_path}' not found in current directory.")
        print("Please download the NREL Eagle Jobs Dataset (241 MB Parquet):")
        print("  https://data.openei.org/submissions/5860")
        print("and save it as 'eagle_data.parquet' in this directory.\n")
        sys.exit(1)

    total_start = time.time()

    for idx, script, description in SCRIPTS:
        print(f"\n[{idx}] Running {script} ({description})...")
        print("-" * 70)
        t0 = time.time()
        res = subprocess.run([sys.executable, script, parquet_path])
        elapsed = time.time() - t0
        if res.returncode != 0:
            print(f"\n[ERROR] Script {script} exited with error code {res.returncode}")
            sys.exit(res.returncode)
        print(f"[OK] Completed {script} in {elapsed:.1f}s")

    total_elapsed = time.time() - total_start
    print("\n" + "=" * 70)
    print(f"ALL EXPERIMENTS COMPLETED SUCCESSFULLY IN {total_elapsed / 60:.1f} MINUTES!")
    print("Output folders created:")
    print("  - results_v2/       (Tables 1 & 2, Figures 1-4)")
    print("  - results_v3/       (5-Fold CV & RF-Original Ablation)")
    print("  - results_q2/       (Temporal Split, HistGB, MLP & Bootstrap CI)")
    print("  - results_revision/ (User-Median Baseline & Temporal Ablation)")
    print("=" * 70)

if __name__ == "__main__":
    main()

"""
Master Production Pipeline Runner.
Orchestrates the entire end-to-end research experiment suite sequentially:
1. Train Source Model on CHB-MIT
2. Evaluate Source Model on Independent Test Patients
3. Run Frozen Target Baseline on Siena Stream
4. Run TTA Baselines (TENT, EATA, SAR)
5. Run Proposed Seizure-Aware Reliability-Gated TTA
6. Execute Final Evaluation & Counterfactual Harm Analysis
7. Regenerate Publication Figures
"""

import os
import sys
import time
import subprocess
import argparse

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
VENV_PYTHON = os.path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe")


def run_step(step_name: str, cmd_args: list):
    print("\n" + "=" * 80)
    print(f"STEP: {step_name.upper()}")
    print("Command:", " ".join(cmd_args))
    print("=" * 80)
    t0 = time.time()
    result = subprocess.run([VENV_PYTHON] + cmd_args, cwd=PROJECT_ROOT)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f"\n[ERROR] Step '{step_name}' failed with return code {result.returncode} after {elapsed:.1f}s")
        sys.exit(result.returncode)
    else:
        print(f"\n[SUCCESS] Step '{step_name}' completed in {elapsed:.1f}s")


def main():
    parser = argparse.ArgumentParser(description="Master Production Pipeline")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--max-train-windows", type=int, default=25000, help="Max source training windows")
    parser.add_argument("--max-val-windows", type=int, default=5000, help="Max source validation windows")
    parser.add_argument("--target-limit", type=int, default=1000, help="Number of target streaming windows")
    args = parser.parse_args()

    overall_t0 = time.time()
    print("=" * 80)
    print("STARTING FULL END-TO-END RESEARCH PRODUCTION PIPELINE")
    print(f"Epochs: {args.epochs} | Train Windows: {args.max_train_windows} | Target Windows: {args.target_limit}")
    print("=" * 80)

    # Step 1: Train Source Model
    train_args = [
        os.path.join("scripts", "05_train_source_model.py"),
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--max-train-windows", str(args.max_train_windows),
        "--max-val-windows", str(args.max_val_windows)
    ]
    run_step("1. Train Source Model", train_args)

    # Step 2: Evaluate on Independent Test Patients
    run_step("2. Evaluate on Test Patients", [os.path.join("scripts", "06_evaluate_source_model.py")])

    # Step 3: Run Frozen Target Baseline
    frozen_args = [os.path.join("scripts", "07_run_frozen_siena.py")]
    if args.target_limit:
        frozen_args += ["--limit", str(args.target_limit)]
    run_step("3. Frozen Target Baseline", frozen_args)

    # Step 4: Run TTA Baselines (TENT, EATA, SAR)
    baselines_args = [os.path.join("scripts", "08_run_tta_baselines.py"), "--methods", "tent", "eata", "sar"]
    if args.target_limit:
        baselines_args += ["--limit", str(args.target_limit)]
    run_step("4. Run TTA Baselines", baselines_args)

    # Step 5: Run Proposed Method
    proposed_args = [os.path.join("scripts", "09_run_proposed_method.py"), "--experiment-id", "e8_proposed_full"]
    if args.target_limit:
        proposed_args += ["--limit", str(args.target_limit)]
    run_step("5. Run Proposed Reliability-Gated TTA", proposed_args)

    # Step 6: Final Evaluation & Counterfactual Harm Analysis
    run_step("6. Final Evaluation & Harm Analysis", [os.path.join("scripts", "10_final_evaluation.py")])

    # Step 7: Regenerate Publication Figures
    run_step("7. Generate Publication Figures", [os.path.join("scripts", "11_generate_figures.py")])

    total_time = time.time() - overall_t0
    print("\n" + "=" * 80)
    print(f"FULL PRODUCTION PIPELINE COMPLETED SUCCESSFULLY IN {total_time/60:.2f} MINUTES!")
    print("=" * 80)


if __name__ == '__main__':
    main()

# src/experiments/run_classical_parity_sweep.py
# Experiment Harness: Classical SVM Overshoot Sweep for Parity Dataset

import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_PATH = os.path.join(ROOT_DIR, "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from phase1.SVM_Parity import evaluate_parity_experiment
from utils.classical_sweep import DEFAULT_OVERSHOOT_STAGES, execute_classical_sweep


def _run_stage(step: dict, timestamp: str, output_dir: str) -> tuple[dict, int | None]:
    metrics = evaluate_parity_experiment(
        C_val=step["C"],
        gamma_val=step["gamma"],
        stage_label=step["stage"],
        timestamp=timestamp,
        output_dir=output_dir,
    )
    return metrics, None


def run_classical_parity_sweep() -> str:
    return execute_classical_sweep(
        root_dir=ROOT_DIR,
        family_name="SVM_Parity",
        banner_title="STARTING CLASSICAL SVM OVERSHOOT SWEEP",
        completion_message="CLASSICAL SWEEP COMPLETE. Logging to fine-grained CSVs successful.",
        stages=DEFAULT_OVERSHOOT_STAGES,
        dataset_csv_name="results_classical_parity_sweeps.csv",
        run_stage=_run_stage,
    )


run_classical_sweep = run_classical_parity_sweep


if __name__ == "__main__":
    run_classical_parity_sweep()
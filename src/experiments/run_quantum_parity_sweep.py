# src/experiments/run_quantum_parity_sweep.py
# Experiment Harness: Quantum QSVM Parity Sweep

import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_PATH = os.path.join(ROOT_DIR, "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from phase2.QSVM_Parity import evaluate_quantum_parity_experiment
from utils.quantum_sweep import (
    DEFAULT_QUANTUM_PARITY_STAGES,
    execute_quantum_sweep,
)


def _run_stage(step: dict, timestamp: str, output_dir: str) -> tuple[dict, int | None]:
    metrics = evaluate_quantum_parity_experiment(
        C_val=step["C"],
        gamma_val=step["gamma"],
        stage_label=step["stage"],
        timestamp=timestamp,
        output_dir=output_dir,
    )
    return metrics, None


def run_quantum_sweep() -> str:
    return execute_quantum_sweep(
        root_dir=ROOT_DIR,
        family_name="QSVM_Parity",
        banner_title="STARTING QUANTUM QSVM PARITY SWEEP",
        completion_message="QUANTUM SWEEP COMPLETE. Logging to fine-grained CSVs successful.",
        stages=DEFAULT_QUANTUM_PARITY_STAGES,
        dataset_csv_name="results_quantum_parity_sweeps.csv",
        run_stage=_run_stage,
        metadata_csv_name="results_parity.csv",
    )


run_quantum_sweep_harness = run_quantum_sweep


if __name__ == "__main__":
    run_quantum_sweep()
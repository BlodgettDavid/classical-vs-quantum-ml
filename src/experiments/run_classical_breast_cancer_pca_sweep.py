# src/experiments/run_classical_breast_cancer_pca_sweep.py

import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_PATH = os.path.join(ROOT_DIR, "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from phase1.SVM_BreastCancer_PCA import evaluate_breast_cancer_experiment
from utils.classical_sweep import execute_classical_sweep

BREAST_CANCER_PCA_STAGES = [
    {"stage": "Stage1", "pca": 2, "C": 0.1, "gamma": 0.01, "desc": "Underfitting Baseline (PCA=2)"},
    {"stage": "Stage2", "pca": 2, "C": 1.0, "gamma": 0.10, "desc": "Moderate Regularization (PCA=2)"},
    {"stage": "Stage3", "pca": 4, "C": 10.0, "gamma": 1.00, "desc": "Higher Dimension (PCA=4)"},
    {"stage": "Stage4", "pca": 4, "C": 1000.0, "gamma": 10.0, "desc": "High Variance (PCA=4)"},
    {"stage": "Stage5", "pca": 8, "C": 100000.0, "gamma": 100.0, "desc": "Max Complexity (PCA=8)"},
]


def _run_stage(step: dict, timestamp: str, output_dir: str) -> tuple[dict, int | None]:
    n_components = step["pca"]
    metrics = evaluate_breast_cancer_experiment(
        n_components=n_components,
        C_val=step["C"],
        gamma_val=step["gamma"],
        stage_label=step["stage"],
        timestamp=timestamp,
        output_dir=output_dir,
    )
    return metrics, None


def run_classical_breast_cancer_sweep() -> str:
    return execute_classical_sweep(
        root_dir=ROOT_DIR,
        family_name="SVM_BreastCancer_PCA",
        banner_title="STARTING CLASSICAL BREAST CANCER PCA SWEEP",
        completion_message="CLASSICAL BREAST CANCER SWEEP COMPLETE. Logging successful.",
        stages=BREAST_CANCER_PCA_STAGES,
        dataset_csv_name="results_classical_breast_cancer_sweeps.csv",
        run_stage=_run_stage,
    )


if __name__ == "__main__":
    run_classical_breast_cancer_sweep()
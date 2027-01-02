# src/experiments/run_quantum_breast_cancer_pca_sweep.py
import os
import sys

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC_PATH = os.path.join(ROOT_DIR, "src")
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from phase3.QSVM_BreastCancer_PCA import evaluate_quantum_breast_cancer_experiment
from utils.config_loader import load_config
from utils.quantum_sweep import (
    DEFAULT_QUANTUM_BREAST_CANCER_PCA_STAGES,
    execute_quantum_sweep,
)


def _run_stage(step: dict, timestamp: str, output_dir: str) -> tuple[dict, int | None]:
    n_components = step["pca"]
    metrics = evaluate_quantum_breast_cancer_experiment(
        n_components=n_components,
        C_val=step["C"],
        gamma_val=step.get("gamma"),
        stage_label=step["stage"],
        timestamp=timestamp,
        output_dir=output_dir,
    )
    return metrics, None


def run_quantum_breast_cancer_sweep() -> str:
    cfg = load_config("quantum_svm_breastcancer.yaml")
    _ = cfg.get("dataset_name", cfg.get("dataset", "breast_cancer"))

    return execute_quantum_sweep(
        root_dir=ROOT_DIR,
        family_name="QSVM_BreastCancer_PCA",
        banner_title="STARTING QUANTUM BREAST CANCER PCA SWEEP",
        completion_message="QUANTUM BREAST CANCER SWEEP COMPLETE. Logging successful.",
        stages=DEFAULT_QUANTUM_BREAST_CANCER_PCA_STAGES,
        dataset_csv_name="results_quantum_breast_cancer_sweeps.csv",
        run_stage=_run_stage,
        metadata_csv_name="results_breast_cancer.csv",
    )


if __name__ == "__main__":
    run_quantum_breast_cancer_sweep()
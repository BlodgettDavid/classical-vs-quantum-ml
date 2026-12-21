# src/phase1/SVM_Parity.py
# Phase 1: Pristine Classical SVM benchmark on Parity Datasets (Supports Standalone & Harness execution)

import os
import sys
import time
from datetime import datetime, timezone
from sklearn.model_selection import train_test_split

# Setup repository paths
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
SRC_PATH = os.path.join(ROOT_DIR, "..", "..", "src")
if os.path.abspath(SRC_PATH) not in sys.path:
    sys.path.append(os.path.abspath(SRC_PATH))

from utils.classical_evaluator import evaluate_model
from utils.classical_pipeline import (
    build_classical_metrics,
    compute_gram_matrix,
    create_svc,
)
from utils.classical_visualizer import (
    plot_confusion_matrix,
    plot_kernel_matrix,
    plot_projected_decision_boundary,
)
from utils.config_loader import load_config, validate_classical_svm_config
from utils.data_loader import load_dataset_by_key
from utils.logger import log_results


def evaluate_parity_experiment(
    C_val=None,
    gamma_val=None,
    stage_label=None,
    timestamp=None,
    output_dir=None,
):
    """
    Core execution pipeline. Can be called standalone or invoked iteratively by a harness.
    """
    # 1. Load and validate configuration from classical_svm_parity.yaml
    raw_cfg = load_config("classical_svm_parity.yaml")
    parsed_cfg = validate_classical_svm_config(raw_cfg)

    dataset = parsed_cfg["dataset_name"]
    split_ratio = parsed_cfg["split_ratio"]
    random_state = parsed_cfg["random_state"]
    scale_data = parsed_cfg["scale_data"]
    pca_components = parsed_cfg["pca_components"]

    kernel = parsed_cfg["kernel"]
    C = float(C_val if C_val is not None else parsed_cfg["C"])
    gamma = gamma_val if gamma_val is not None else parsed_cfg["gamma"]
    degree = parsed_cfg["degree"]

    viz_cfg = raw_cfg.get("visualization") if isinstance(raw_cfg.get("visualization"), dict) else {}
    grid_steps = viz_cfg.get("grid_steps", 100)

    label_suffix = f"_{stage_label}" if stage_label else "_baseline"
    model_name = f"SVM_Parity_{dataset}{label_suffix}"

    print(f"\n--- Running Classical SVM on {dataset} (C={C}, gamma={gamma}, kernel={kernel}) ---")

    # 2. Load dataset
    X, y = load_dataset_by_key(dataset)

    # 3. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=split_ratio, random_state=random_state, stratify=y
    )

    # 4. Instantiate and evaluate Classical SVM
    model = create_svc(
        kernel=kernel,
        C=C,
        gamma=gamma,
        random_state=random_state,
        degree=degree,
    )

    eval_metrics, y_pred = evaluate_model(
        model,
        X_train,
        y_train,
        X_test,
        y_test,
        label=model_name,
        return_predictions=True,
    )

    # 5. Generate visualizations routed to timestamped directory under plots/runs/classical
    run_timestamp = timestamp if timestamp else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")

    if not output_dir:
        output_dir = os.path.join(
            ROOT_DIR, "..", "..", "plots", "runs", "classical", "SVM_Parity", run_timestamp
        )
    os.makedirs(output_dir, exist_ok=True)

    plot_start_time = time.perf_counter()

    boundary_filename = f"svm_{dataset}{label_suffix}_{kernel}_boundary_{run_timestamp}.png"
    plot_projected_decision_boundary(
        model,
        X_test,
        y_test,
        title=f"Classical SVM Parity Decision Boundary ({kernel.upper()} kernel)",
        save=True,
        show=False,
        filename=boundary_filename,
        do_pca=True,
        grid_steps=grid_steps,
        output_dir=output_dir,
    )

    gram_matrix = compute_gram_matrix(
        X_train,
        kernel=kernel,
        gamma=gamma,
        degree=degree,
        coef0=0.0,
    )

    kernel_filename = f"svm_{dataset}{label_suffix}_{kernel}_kernel_{run_timestamp}.png"
    plot_kernel_matrix(
        gram_matrix,
        title=f"Kernel Matrix ({dataset}{label_suffix}, {kernel.upper()} kernel)",
        save=True,
        show=False,
        filename=kernel_filename,
        output_dir=output_dir,
    )

    cm_filename = f"svm_{dataset}{label_suffix}_{kernel}_cm_{run_timestamp}.png"
    plot_confusion_matrix(
        y_test,
        y_pred,
        title=f"Confusion Matrix ({dataset}{label_suffix}, {kernel.upper()} kernel)",
        save=True,
        show=False,
        filename=cm_filename,
        output_dir=output_dir,
    )

    total_plotting_runtime = round(time.perf_counter() - plot_start_time, 4)

    # 6. Construct enriched metrics dictionary aligned with FIELDNAMES
    metrics = build_classical_metrics(
        eval_metrics,
        model_name=model_name,
        dataset=dataset,
        kernel=kernel,
        C=C,
        gamma=gamma,
        degree=degree,
        split_ratio=split_ratio,
        random_state=random_state,
        scale_data=scale_data,
        pca_components=pca_components,
        n_train_samples=len(X_train),
        n_test_samples=len(X_test),
        plotting_runtime=total_plotting_runtime,
        timestamp=run_timestamp,
    )

    log_results(metrics)

    print(f"=== Results for {model_name} ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    return metrics


if __name__ == "__main__":
    print("\n--- Running Classical SVM Parity Standalone ---")
    evaluate_parity_experiment()
# src/phase2/QSVM_Parity.py
# Phase 2: Quantum SVM benchmark on Parity Datasets (Supports Standalone & Harness execution)

import os
import sys
import time
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
SRC_PATH = os.path.join(ROOT_DIR, "..", "..", "src")
if os.path.abspath(SRC_PATH) not in sys.path:
    sys.path.append(os.path.abspath(SRC_PATH))

from utils.logger import log_results
from utils.quantum_evaluator import evaluate_quantum_model
from utils.quantum_pipeline import (
    build_feature_map,
    build_quantum_2d_boundary_inputs,
    build_quantum_metrics,
    get_quantum_kernel,
    load_quantum_config,
    load_quantum_dataset,
    resolve_quantum_run_context,
    resolve_quantum_runtime_config,
)
from utils.quantum_visualizer import (
    plot_qsvm_decision_boundary,
    plot_quantum_confusion_matrix,
    plot_quantum_kernel_matrix,
)

PARITY_REQUIRED_KEYS = ("dataset_name", "split_ratio", "random_state", "scale_data", "quantum_params")


def evaluate_quantum_parity_experiment(
    C_val=None,
    gamma_val=None,
    stage_label=None,
    timestamp=None,
    output_dir=None,
    config_name="quantum_svm_parity.yaml",
):
    # 1. Load and normalize configuration
    cfg = load_quantum_config(config_name, PARITY_REQUIRED_KEYS)
    dataset = str(cfg["dataset_name"])
    split_ratio = float(cfg["split_ratio"])
    random_state = int(cfg["random_state"])
    scale_data = bool(cfg["scale_data"])
    pca_components = cfg.get("pca_components", [0])
    svm_params = cfg.get("svm_params") or {}
    C = float(C_val if C_val is not None else svm_params.get("C", 1.0))
    degree = int(svm_params.get("degree", 0))
    grid_steps = int((cfg.get("visualization") or {}).get("grid_steps", 50))
    runtime_cfg = resolve_quantum_runtime_config(cfg, default_qubits=4)

    run_ctx = resolve_quantum_run_context(
        runner_name="QSVM_Parity",
        dataset_label=dataset,
        stage_label=stage_label,
        timestamp=timestamp,
        output_dir=output_dir,
    )
    print(f"\n--- Running QSVM on {dataset} (C={C}, map={runtime_cfg['feature_map_name']}) ---")

    # 2. Load dataset & split
    X, y = load_quantum_dataset(dataset, num_bits=runtime_cfg["num_qubits"], allow_parity_fallback=True)
    if scale_data:
        X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=split_ratio, random_state=random_state, stratify=y
    )

    # 3. Build quantum kernel & evaluate
    feature_map = build_feature_map(runtime_cfg["feature_map_config"], runtime_cfg["num_qubits"])
    qkernel = get_quantum_kernel(feature_map, runtime_cfg["backend_config"])
    qsvm = SVC(kernel="precomputed", C=C, random_state=random_state)

    eval_res = evaluate_quantum_model(
        qsvm=qsvm,
        qkernel=qkernel,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        label=run_ctx.model_name,
        feature_map=feature_map,
        backend_name=runtime_cfg["backend_type"],
    )

    # 4. Generate visualizations
    plot_start = time.perf_counter()
    plot_quantum_kernel_matrix(
        eval_res["matrix_train"],
        title=f"QSVM Parity Kernel Matrix ({dataset}){run_ctx.label_suffix}",
        save=True, show=False,
        filename=f"qsvm_parity_kernel{run_ctx.label_suffix}.png",
        output_dir=run_ctx.output_dir,
    )
    plot_quantum_confusion_matrix(
        y_test, eval_res["y_pred"],
        title=f"QSVM Parity Confusion Matrix ({dataset}){run_ctx.label_suffix}",
        save=True, show=False,
        filename=f"qsvm_parity_confusion_matrix{run_ctx.label_suffix}.png",
        output_dir=run_ctx.output_dir,
    )
    X_2d, wrapper_2d, db_title = build_quantum_2d_boundary_inputs(
        qsvm=qsvm,
        qkernel=qkernel,
        X_plot=X_train,
        base_title=f"QSVM Parity Decision Boundary ({dataset}){run_ctx.label_suffix}",
        random_state=random_state,
    )
    plot_qsvm_decision_boundary(
        model=wrapper_2d, X=X_2d, y=y_train, title=db_title,
        save=True, show=False,
        filename=f"qsvm_parity_decision_boundary{run_ctx.label_suffix}.png",
        output_dir=run_ctx.output_dir,
        grid_steps=grid_steps,
    )
    plotting_runtime = time.perf_counter() - plot_start

    # 5. Build metrics & log
    pca_logged = pca_components[0] if isinstance(pca_components, list) and len(pca_components) == 1 else pca_components
    metrics = build_quantum_metrics(
        eval_res,
        model_name=run_ctx.model_name,
        dataset=dataset,
        backend_type=runtime_cfg["backend_type"],
        C_val=C,
        gamma=gamma_val,
        degree=degree,
        split_ratio=split_ratio,
        random_state=random_state,
        scale_data=scale_data,
        pca_components=pca_logged,
        n_train_samples=len(X_train),
        n_test_samples=len(X_test),
        feature_map_name=runtime_cfg["feature_map_name"],
        reps=runtime_cfg["reps"],
        entanglement=runtime_cfg["entanglement"],
        plotting_runtime=plotting_runtime,
        run_timestamp=run_ctx.run_timestamp,
    )
    log_results(metrics)

    print(f"=== Results for {run_ctx.model_name} ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")
    return metrics


if __name__ == "__main__":
    print("\n--- Running Quantum SVM Parity Standalone ---")
    evaluate_quantum_parity_experiment()
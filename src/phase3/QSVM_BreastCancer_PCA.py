# src/phase3/QSVM_BreastCancer_PCA.py
# Phase 3: Quantum SVM benchmark on Breast Cancer PCA (Supports Standalone & Harness execution)

import os
import sys
import time
import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
SRC_PATH = os.path.join(ROOT_DIR, "..", "..", "src")
if os.path.abspath(SRC_PATH) not in sys.path:
    sys.path.append(os.path.abspath(SRC_PATH))

from utils.logger import log_results
from utils.quantum_evaluator import evaluate_quantum_model
from utils.quantum_pipeline import (
    QuantumSVCWrapper,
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

BREAST_CANCER_REQUIRED_KEYS = (
    "dataset_name",
    "split_ratio",
    "random_state",
    "scale_data",
    "pca_components",
    "quantum_params",
)

ANGLE_SCALE_RANGES = {
    "minmax_0_pi": (0.0, float(np.pi)),
    "minmax_neg_pi_pi": (-float(np.pi), float(np.pi)),
}


def _fit_angle_scaler(angle_scale: str | None, X_train: np.ndarray):
    if angle_scale is None:
        return None
    if angle_scale not in ANGLE_SCALE_RANGES:
        raise ValueError(
            f"Unsupported angle_scale={angle_scale!r}; expected one of {tuple(ANGLE_SCALE_RANGES)}."
        )
    scaler = MinMaxScaler(feature_range=ANGLE_SCALE_RANGES[angle_scale])
    scaler.fit(X_train)
    return scaler


def evaluate_quantum_breast_cancer_experiment(
    n_components=None,
    C_val=None,
    gamma_val=None,
    stage_label=None,
    timestamp=None,
    output_dir=None,
    config_name="quantum_svm_breastcancer.yaml",
    angle_scale=None,
):
    # 1. Load and normalize configuration
    cfg = load_quantum_config(config_name, BREAST_CANCER_REQUIRED_KEYS)
    dataset = str(cfg["dataset_name"])
    split_ratio = float(cfg["split_ratio"])
    random_state = int(cfg["random_state"])
    scale_data = bool(cfg["scale_data"])
    cfg_pca = cfg.get("pca_components") or [2]
    default_pca = int(cfg_pca[0] if isinstance(cfg_pca, list) else cfg_pca)
    pca_dims = int(n_components if n_components is not None else default_pca)
    svm_params = cfg.get("svm_params") or {}
    C = float(C_val if C_val is not None else svm_params.get("C", 1.0))
    degree = int(svm_params.get("degree", 0))
    grid_steps = int((cfg.get("visualization") or {}).get("grid_steps", 50))
    runtime_cfg = resolve_quantum_runtime_config(cfg, default_qubits=pca_dims)

    run_ctx = resolve_quantum_run_context(
        runner_name="QSVM_BreastCancer_PCA",
        dataset_label=dataset,
        stage_label=stage_label,
        timestamp=timestamp,
        output_dir=output_dir,
    )
    print(f"\n--- Running QSVM on {dataset} (PCA={pca_dims}, C={C}) ---")

    # 2. Load dataset, split, scale, apply PCA, and optionally scale angles
    X, y = load_quantum_dataset(dataset, allow_parity_fallback=False)
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=split_ratio, random_state=random_state, stratify=y
    )
    if scale_data:
        scaler = StandardScaler()
        X_train_raw = scaler.fit_transform(X_train_raw)
        X_test_raw = scaler.transform(X_test_raw)
    pca = PCA(n_components=pca_dims, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train_raw)
    X_test_pca = pca.transform(X_test_raw)

    angle_scaler = _fit_angle_scaler(angle_scale, X_train_pca)
    if angle_scaler is not None:
        X_train = angle_scaler.transform(X_train_pca)
        X_test = angle_scaler.transform(X_test_pca)
    else:
        X_train = X_train_pca
        X_test = X_test_pca

    # 3. Build quantum kernel & evaluate
    feature_map = build_feature_map(runtime_cfg["feature_map_config"], pca_dims)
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
        title=f"QSVM Breast Cancer Kernel Matrix ({dataset}){run_ctx.label_suffix}",
        save=True, show=False,
        filename=f"qsvm_breast_cancer_kernel{run_ctx.label_suffix}.png",
        output_dir=run_ctx.output_dir,
    )
    plot_quantum_confusion_matrix(
        y_test, eval_res["y_pred"],
        title=f"QSVM Breast Cancer Confusion Matrix ({dataset}){run_ctx.label_suffix}",
        save=True, show=False,
        filename=f"qsvm_breast_cancer_confusion_matrix{run_ctx.label_suffix}.png",
        output_dir=run_ctx.output_dir,
    )

    X_2d, wrapper_2d, db_title = build_quantum_2d_boundary_inputs(
        qsvm=qsvm,
        qkernel=qkernel,
        X_plot=X_train_pca,
        base_title=f"QSVM Breast Cancer Decision Boundary ({dataset}){run_ctx.label_suffix}",
        random_state=random_state,
        pre_pca_components=pca_dims,
    )
    if wrapper_2d is not None and angle_scaler is not None:
        wrapper_2d = QuantumSVCWrapper(
            qsvm,
            qkernel,
            X_2d,
            input_transform=angle_scaler.transform,
        )

    plot_qsvm_decision_boundary(
        model=wrapper_2d, X=X_2d, y=y_train, title=db_title,
        save=True, show=False,
        filename=f"qsvm_breast_cancer_decision_boundary{run_ctx.label_suffix}.png",
        output_dir=run_ctx.output_dir,
        grid_steps=grid_steps,
    )
    plotting_runtime = time.perf_counter() - plot_start

    # 5. Build metrics & log
    metrics = build_quantum_metrics(
        eval_res,
        model_name=run_ctx.model_name,
        dataset=f"{dataset}_pca{pca_dims}",
        backend_type=runtime_cfg["backend_type"],
        C_val=C,
        gamma=gamma_val,
        degree=degree,
        split_ratio=split_ratio,
        random_state=random_state,
        scale_data=scale_data,
        pca_components=pca_dims,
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
    print("\n--- Running Quantum SVM Breast Cancer PCA Standalone ---")
    evaluate_quantum_breast_cancer_experiment()
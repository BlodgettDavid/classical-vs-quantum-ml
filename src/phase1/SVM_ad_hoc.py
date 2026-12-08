# src/phase1/SVM_ad_hoc.py
# Phase 1: Classical SVM Baseline on pre-split ad_hoc Dataset

import os
import sys
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import linear_kernel, polynomial_kernel, rbf_kernel
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
SRC_PATH = os.path.abspath(os.path.join(ROOT_DIR, ".."))
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from utils.classical_evaluator import evaluate_model
from utils.classical_visualizer import (
    plot_confusion_matrix,
    plot_kernel_matrix,
    plot_projected_decision_boundary,
)
from utils.config_loader import load_config
from utils.data_loader import load_dataset_from_config
from utils.logger import log_results

TEMPLATE_CONFIG_NAME = "templates/classical_svm_ad_hoc.yaml"


def _extract_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    if "label" in df.columns:
        target_col = "label"
    elif "target" in df.columns:
        target_col = "target"
    else:
        target_col = df.columns[-1]

    X = df.drop(columns=[target_col]).to_numpy(dtype=float)
    y = df[target_col].to_numpy()
    return X, y


def _resolve_pca_components(cfg: dict, n_features: int) -> int | None:
    raw = cfg.get("pca_components", None)
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        if len(raw) == 0:
            return None
        val = raw[0]
    else:
        val = raw
    if val is None or int(val) <= 0:
        return None
    return min(int(val), n_features)


def evaluate_ad_hoc_svm(
    config_name: str = TEMPLATE_CONFIG_NAME,
    timestamp: str | None = None,
    output_dir: str | None = None,
) -> dict:
    cfg = load_config(config_name)
    raw_loaded = load_dataset_from_config(config_name)

    if isinstance(raw_loaded, tuple) and len(raw_loaded) == 2:
        dataset_data, resolved_cfg = raw_loaded
        if isinstance(resolved_cfg, dict):
            cfg = {**cfg, **resolved_cfg}
    else:
        dataset_data = raw_loaded

    if not isinstance(dataset_data, dict) or "train" not in dataset_data or "test" not in dataset_data:
        raise ValueError(
            f"Expected pre-split dict with 'train' and 'test' for {config_name}, got {type(dataset_data)}"
        )

    X_train, y_train = _extract_xy(dataset_data["train"])
    X_test, y_test = _extract_xy(dataset_data["test"])

    dataset_name = cfg.get("dataset_name", "ad_hoc")
    random_state = int(cfg.get("random_state", 42))
    scale_data = bool(cfg.get("scale_data", False))
    n_pca = _resolve_pca_components(cfg, X_train.shape[1])

    if scale_data:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    if n_pca is not None:
        pca = PCA(n_components=n_pca, random_state=random_state)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)

    svm_params = cfg.get("svm_params", {})
    kernel = str(svm_params.get("kernel", "rbf"))
    C = float(svm_params.get("C", 1.0))
    gamma = svm_params.get("gamma", "scale")
    degree = int(svm_params.get("degree", 3))

    model_name = f"SVM_{dataset_name}_{kernel.upper()}"
    model = SVC(kernel=kernel, C=C, gamma=gamma, degree=degree, random_state=random_state)

    metrics = evaluate_model(model, X_train, y_train, X_test, y_test, label=model_name)

    metrics["model"] = model_name
    metrics["dataset"] = dataset_name
    metrics["backend"] = "CPU_Classical"
    metrics["generalization_gap"] = round(metrics["train_accuracy"] - metrics["accuracy"], 4)
    metrics["kernel"] = kernel
    metrics["C"] = C
    metrics["gamma"] = gamma
    metrics["degree"] = degree if kernel == "poly" else 0
    metrics["split_ratio"] = "pre-split"
    metrics["random_state"] = random_state
    metrics["pca_components"] = n_pca if n_pca is not None else 0
    metrics["n_train_samples"] = len(X_train)
    metrics["n_test_samples"] = len(X_test)
    metrics["num_qubits"] = 0
    metrics["circuit_depth"] = 0
    metrics["feature_map"] = "N/A"
    metrics["reps"] = 0
    metrics["entanglement"] = "N/A"

    run_timestamp = timestamp if timestamp else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    if not output_dir:
        output_dir = os.path.join(
            ROOT_DIR, "..", "..", "plots", "runs", "classical", "SVM_ad_hoc", run_timestamp
        )
    os.makedirs(output_dir, exist_ok=True)

    plot_start_time = time.perf_counter()

    if X_test.shape[1] == 2:
        boundary_filename = f"svm_{dataset_name}_{kernel}_boundary_{run_timestamp}.png"
        boundary_path, _ = plot_projected_decision_boundary(
            model,
            X_test,
            y_test,
            title=f"Classical SVM Decision Boundary ({dataset_name}, {kernel.upper()})",
            save=True,
            show=False,
            filename=boundary_filename,
            do_pca=False,
            grid_steps=100,
        )
        target_boundary_path = os.path.join(output_dir, boundary_filename)
        if boundary_path and os.path.exists(boundary_path) and os.path.abspath(boundary_path) != os.path.abspath(target_boundary_path):
            os.replace(boundary_path, target_boundary_path)

    if kernel == "rbf":
        gamma_val = (1.0 / X_train.shape[1]) if gamma == "scale" else float(gamma)
        gram_matrix = rbf_kernel(X_train, X_train, gamma=gamma_val)
    elif kernel == "poly":
        gamma_val = (1.0 / X_train.shape[1]) if gamma == "scale" else float(gamma)
        gram_matrix = polynomial_kernel(X_train, X_train, degree=degree, gamma=gamma_val)
    elif kernel == "linear":
        gram_matrix = linear_kernel(X_train, X_train)
    else:
        gram_matrix = np.dot(X_train, X_train.T)

    kernel_filename = f"svm_{dataset_name}_{kernel}_kernel_{run_timestamp}.png"
    plot_kernel_matrix(
        gram_matrix,
        title=f"Kernel Matrix ({dataset_name}, {kernel.upper()})",
        save=True,
        show=False,
        filename=kernel_filename,
        output_dir=output_dir,
    )

    y_pred = model.predict(X_test)
    cm_filename = f"svm_{dataset_name}_{kernel}_cm_{run_timestamp}.png"
    plot_confusion_matrix(
        y_test,
        y_pred,
        title=f"Confusion Matrix ({dataset_name}, {kernel.upper()})",
        save=True,
        show=False,
        filename=cm_filename,
        output_dir=output_dir,
    )

    metrics["plotting_runtime"] = round(time.perf_counter() - plot_start_time, 4)
    log_results(metrics)

    print(f"\n=== Results for {model_name} ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    return metrics


if __name__ == "__main__":
    evaluate_ad_hoc_svm()
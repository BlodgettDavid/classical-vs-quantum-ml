# src/phase2/QSVM_ad_hoc.py
# Phase 2: Quantum QSVM benchmark on pre-split ad_hoc dataset using template config

import os
import sys
import time
import tracemalloc
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import psutil
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from qiskit.circuit.library import PauliFeatureMap, ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityStatevectorKernel

# Setup repository paths
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
SRC_PATH = os.path.abspath(os.path.join(ROOT_DIR, ".."))
if SRC_PATH not in sys.path:
    sys.path.append(SRC_PATH)

from utils.config_loader import load_config
from utils.data_loader import load_dataset_from_config
from utils.logger import log_results
from utils.quantum_visualizer import (
    plot_qsvm_decision_boundary,
    plot_quantum_confusion_matrix,
    plot_quantum_kernel_matrix,
)

TEMPLATE_CONFIG_NAME = "templates/quantum_svm_ad_hoc.yaml"


def _extract_xy(df: pd.DataFrame):
    target_col = "target" if "target" in df.columns else df.columns[-1]
    X = df.drop(columns=[target_col]).to_numpy(dtype=float)
    y = df[target_col].to_numpy()
    return X, y


def _resolve_pca_components(cfg: dict, n_features: int):
    raw_pca = cfg.get("pca_components", [0])
    if isinstance(raw_pca, list):
        val = raw_pca[0] if len(raw_pca) > 0 else 0
    else:
        val = raw_pca
    if val is None or int(val) <= 0:
        return None
    return min(int(val), n_features)


def build_feature_map(q_params: dict, num_qubits: int):
    fm_name = q_params.get("feature_map", "ZZFeatureMap")
    reps = int(q_params.get("reps", 2))
    entanglement = q_params.get("entanglement", "full")

    if fm_name == "ZZFeatureMap":
        return ZZFeatureMap(
            feature_dimension=num_qubits,
            reps=reps,
            entanglement=entanglement,
        )
    if fm_name == "PauliFeatureMap":
        paulis = q_params.get("paulis", ["Z", "ZZ"])
        return PauliFeatureMap(
            feature_dimension=num_qubits,
            reps=reps,
            entanglement=entanglement,
            paulis=paulis,
        )
    raise ValueError(f"Unsupported feature_map: {fm_name}")


def evaluate_ad_hoc_qsvm(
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
            f"Expected pre-split dict with 'train' and 'test' in loader output for {config_name}, got {type(dataset_data)}"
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

    q_params = cfg.get("quantum_params", {})
    backend_name = q_params.get("backend", "CPU_Quantum_Simulator")
    fm_name = q_params.get("feature_map", "ZZFeatureMap")
    reps = int(q_params.get("reps", 2))
    entanglement = q_params.get("entanglement", "full")
    num_qubits = int(q_params.get("num_qubits", X_train.shape[1]))

    if X_train.shape[1] != num_qubits:
        raise ValueError(
            f"Feature count ({X_train.shape[1]}) does not match num_qubits ({num_qubits})."
        )

    feature_map = build_feature_map(q_params, num_qubits=num_qubits)
    circuit_depth = int(feature_map.decompose().depth())
    qkernel = FidelityStatevectorKernel(feature_map=feature_map)

    model_name = f"QSVM_{dataset_name}_{fm_name}"
    process = psutil.Process()

    # --- Training Phase (Quantum Kernel + SVC fit) ---
    tracemalloc.start()
    cpu_start_train = process.cpu_times()
    start_train = time.perf_counter()

    K_train = qkernel.evaluate(x_vec=X_train)
    model = SVC(kernel="precomputed", random_state=random_state)
    model.fit(K_train, y_train)

    end_train = time.perf_counter()
    cpu_end_train = process.cpu_times()
    train_runtime = end_train - start_train
    train_cpu_seconds = (cpu_end_train.user - cpu_start_train.user) + (
        cpu_end_train.system - cpu_start_train.system
    )
    _, train_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # --- Prediction Phase (Test Kernel + SVC predict) ---
    tracemalloc.start()
    start_pred = time.perf_counter()

    K_test = qkernel.evaluate(x_vec=X_test, y_vec=X_train)
    y_pred = model.predict(K_test)
    y_train_pred = model.predict(K_train)

    end_pred = time.perf_counter()
    predict_runtime = end_pred - start_pred
    _, pred_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    peak_mem_mb = max(train_peak_bytes, pred_peak_bytes) / (1024**2)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="binary", zero_division=0)
    rec = recall_score(y_test, y_pred, average="binary", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="binary", zero_division=0)
    train_acc = accuracy_score(y_train, y_train_pred)

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
    else:
        tn, fp, fn, tp = 0, 0, 0, 0

    # --- Visualizations ---
    run_timestamp = (
        timestamp
        if timestamp
        else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
    )
    if not output_dir:
        output_dir = os.path.join(
            ROOT_DIR, "..", "..", "plots", "runs", "quantum", "QSVM_ad_hoc", run_timestamp
        )
    os.makedirs(output_dir, exist_ok=True)

    plot_start_time = time.perf_counter()

    kernel_filename = f"qsvm_{dataset_name}_{fm_name.lower()}_kernel_{run_timestamp}.png"
    plot_quantum_kernel_matrix(
        K_train,
        title=f"Quantum Kernel Matrix ({dataset_name}, {fm_name})",
        save=True,
        show=False,
        filename=kernel_filename,
        output_dir=output_dir,
    )

    cm_filename = f"qsvm_{dataset_name}_{fm_name.lower()}_cm_{run_timestamp}.png"
    plot_quantum_confusion_matrix(
        y_test,
        y_pred,
        title=f"Confusion Matrix ({dataset_name}, {fm_name})",
        save=True,
        show=False,
        filename=cm_filename,
        output_dir=output_dir,
    )

    if X_test.shape[1] == 2:
        x_min, x_max = X_test[:, 0].min() - 0.5, X_test[:, 0].max() + 0.5
        y_min, y_max = X_test[:, 1].min() - 0.5, X_test[:, 1].max() + 0.5
        xx, yy = np.meshgrid(
            np.arange(x_min, x_max, 0.1),
            np.arange(y_min, y_max, 0.1),
        )
        grid_points = np.c_[xx.ravel(), yy.ravel()]
        K_grid = qkernel.evaluate(x_vec=grid_points, y_vec=X_train)
        grid_preds = model.predict(K_grid).reshape(xx.shape)

        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 6))
        ax.contourf(xx, yy, grid_preds, alpha=0.3, cmap=plt.cm.coolwarm)
        ax.scatter(
            X_test[:, 0], X_test[:, 1], c=y_test, edgecolors="k", cmap=plt.cm.coolwarm, s=40
        )
        ax.set_title(f"QSVM Decision Boundary ({dataset_name}, {fm_name})")
        ax.set_xlabel("x1", fontweight="bold")
        ax.set_ylabel("x2", fontweight="bold")
        fig.tight_layout()
        boundary_path = os.path.join(
            output_dir, f"qsvm_{dataset_name}_{fm_name.lower()}_boundary_{run_timestamp}.png"
        )
        fig.savefig(boundary_path, dpi=120)
        plt.close(fig)

    total_plotting_runtime = round(time.perf_counter() - plot_start_time, 4)

    metrics = {
        "model": model_name,
        "dataset": dataset_name,
        "backend": backend_name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "train_accuracy": round(train_acc, 4),
        "generalization_gap": round(train_acc - acc, 4),
        "training_runtime": round(train_runtime, 4),
        "prediction_runtime": round(predict_runtime, 4),
        "plotting_runtime": total_plotting_runtime,
        "feasibility": True,
        "memory_MB": round(peak_mem_mb, 2),
        "cpu_percent": round(train_cpu_seconds, 2),
        "support_vectors": int(len(getattr(model, "support_", []))),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
        "kernel": "precomputed",
        "C": getattr(model, "C", 1.0),
        "gamma": "N/A",
        "degree": 0,
        "split_ratio": "pre-split",
        "random_state": random_state,
        "pca_components": n_pca if n_pca is not None else 0,
        "n_train_samples": len(X_train),
        "n_test_samples": len(X_test),
        "num_qubits": num_qubits,
        "circuit_depth": circuit_depth,
        "feature_map": fm_name,
        "reps": reps,
        "entanglement": entanglement,
        "timestamp": run_timestamp,
    }

    log_results(metrics)
    return metrics


if __name__ == "__main__":
    results = evaluate_ad_hoc_qsvm()
    print(f"\n=== Results for {results['model']} ===")
    for k, v in results.items():
        print(f"{k}: {v}")
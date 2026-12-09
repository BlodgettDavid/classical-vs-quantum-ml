# src/phase3/QSVM_wine_top6.py
# Phase 3: Quantum QSVM benchmark on wine_top6 Dataset (6 features / 6 qubits)

import os
import sys
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC



from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit.circuit.library import ZZFeatureMap, PauliFeatureMap
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
from qiskit_machine_learning.kernels import FidelityStatevectorKernel, FidelityQuantumKernel
from qiskit_machine_learning.state_fidelities import ComputeUncompute


ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
SRC_PATH = os.path.abspath(os.path.join(ROOT_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(ROOT_DIR, "..", ".."))
for path in (REPO_ROOT, SRC_PATH):
    if path not in sys.path:
        sys.path.insert(0, path)

from utils.config_loader import load_config
from utils.data_loader import load_dataset_from_config
from utils.quantum_evaluator import evaluate_quantum_model
from utils.logger import log_results
from utils.quantum_visualizer import (
    plot_quantum_kernel_matrix,
    plot_quantum_confusion_matrix,
    plot_qsvm_decision_boundary,
)

TEMPLATE_CONFIG_NAME = "templates/quantum_svm_wine_top6.yaml"


def _extract_xy(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    target_col = "target" if "target" in df.columns else df.columns[-1]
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


def build_feature_map(fm_name: str, num_qubits: int, reps: int = 2, entanglement: str = "full"):
    if fm_name == "ZZFeatureMap":
        return ZZFeatureMap(
            feature_dimension=num_qubits,
            reps=reps,
            entanglement=entanglement,
        )
    if fm_name == "PauliFeatureMap":
        return PauliFeatureMap(
            feature_dimension=num_qubits,
            reps=reps,
            entanglement=entanglement,
        )
    raise ValueError(f"Unsupported feature map: {fm_name}")

def get_quantum_kernel(feature_map, quantum_params: dict):
    backend_name = str(quantum_params.get("backend", "CPU_Quantum_Simulator"))
    shots = quantum_params.get("shots", None)
    if shots is None:
        return FidelityStatevectorKernel(feature_map=feature_map)
    backend = AerSimulator()
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    sampler = AerSamplerV2.from_backend(backend, default_shots=int(shots))
    fidelity = ComputeUncompute(sampler=sampler, pass_manager=pm)
    return FidelityQuantumKernel(feature_map=feature_map, fidelity=fidelity)

def evaluate_quantum_wine_top6(
    config_name: str = TEMPLATE_CONFIG_NAME,
    timestamp: str | None = None,
    output_dir: str | None = None,
    plot_boundary: bool = True,
    grid_steps: int = 20,
) -> dict:
    cfg = load_config(config_name)
    raw_loaded = load_dataset_from_config(config_name)

    if isinstance(raw_loaded, tuple) and len(raw_loaded) == 2:
        dataset_data, resolved_cfg = raw_loaded
        if isinstance(resolved_cfg, dict):
            cfg = {**cfg, **resolved_cfg}
    else:
        dataset_data = raw_loaded

    if isinstance(dataset_data, dict) and "train" in dataset_data and "test" in dataset_data:
        X_train, y_train = _extract_xy(dataset_data["train"])
        X_test, y_test = _extract_xy(dataset_data["test"])
    elif isinstance(dataset_data, pd.DataFrame):
        X, y = _extract_xy(dataset_data)
        split_ratio = float(cfg.get("split_ratio", 0.20))
        random_state = int(cfg.get("random_state", 42))
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=split_ratio, random_state=random_state, stratify=y
        )
    else:
        raise ValueError(f"Unsupported dataset payload for {config_name}: {type(dataset_data)}")

    dataset_name = str(cfg.get("dataset_name", "wine_top6"))
    split_ratio = float(cfg.get("split_ratio", 0.20))
    random_state = int(cfg.get("random_state", 42))
    scale_data = bool(cfg.get("scale_data", True))
    n_pca = _resolve_pca_components(cfg, X_train.shape[1])

    if scale_data:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    if n_pca is not None:
        pca = PCA(n_components=n_pca, random_state=random_state)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)

    quantum_params = cfg.get("quantum_params", {})
    backend_name = str(quantum_params.get("backend", "CPU_Quantum_Simulator"))
    fm_name = str(quantum_params.get("feature_map", "ZZFeatureMap"))
    reps = int(quantum_params.get("reps", 2))
    entanglement = str(quantum_params.get("entanglement", "full"))
    num_qubits = n_pca if n_pca is not None else int(quantum_params.get("num_qubits", X_train.shape[1]))

    if num_qubits != X_train.shape[1]:
        raise ValueError(
            f"num_qubits ({num_qubits}) does not match feature count ({X_train.shape[1]})"
        )

    angle_scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_train_q = angle_scaler.fit_transform(X_train)
    X_test_q = angle_scaler.transform(X_test)

    feature_map = build_feature_map(fm_name, num_qubits=num_qubits, reps=reps, entanglement=entanglement)
    qkernel = get_quantum_kernel(feature_map, quantum_params)

    svm_params = cfg.get("svm_params", {})
    C_val = float(svm_params.get("C", 1.0))
    qsvm = SVC(kernel="precomputed", C=C_val)

    model_name = f"QSVM_{dataset_name}_{fm_name}"
    run_timestamp = timestamp if timestamp else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")

    if not output_dir:
        output_dir = os.path.join(
            ROOT_DIR, "..", "..", "plots", "runs", "quantum", "QSVM_wine_top6", run_timestamp
        )
    os.makedirs(output_dir, exist_ok=True)

    print(
        f"\n--- Running {model_name} on {dataset_name} "
        f"(qubits={num_qubits}, reps={reps}, entanglement={entanglement}, PCA={n_pca or 0}) [Run: {run_timestamp}] ---"
    )

    eval_res = evaluate_quantum_model(
        qsvm=qsvm,
        qkernel=qkernel,
        X_train=X_train_q,
        y_train=y_train,
        X_test=X_test_q,
        y_test=y_test,
        label=model_name,
        feature_map=feature_map,
        backend_name=backend_name,
    )

    plot_start = time.perf_counter()
    pca_tag = f"pca{n_pca}" if n_pca is not None else "pca0"
    kernel_filename = f"qsvm_{dataset_name}_{pca_tag}_{fm_name.lower()}_kernel_{run_timestamp}.png"
    cm_filename = f"qsvm_{dataset_name}_{pca_tag}_{fm_name.lower()}_cm_{run_timestamp}.png"

    plot_quantum_kernel_matrix(
        eval_res["matrix_train"],
        title=f"Quantum Kernel Matrix ({dataset_name}, {pca_tag}, {fm_name})",
        filename=kernel_filename,
        output_dir=output_dir,
        save=True,
        show=False,
    )
    plot_quantum_confusion_matrix(
        y_true=y_test,
        y_pred=eval_res["y_pred"],
        title=f"Quantum Confusion Matrix ({dataset_name}, {pca_tag}, {fm_name})",
        filename=cm_filename,
        output_dir=output_dir,
        save=True,
        show=False,
    )

    if plot_boundary:
        boundary_filename = f"qsvm_{dataset_name}_{pca_tag}_{fm_name.lower()}_boundary_{run_timestamp}.png"

        class QuantumSVCWrapper:
            def __init__(self, model, kernel, X_ref):
                self.model = model
                self.kernel = kernel
                self.X_ref = X_ref

            def decision_function(self, X_grid):
                K_grid = self.kernel.evaluate(x_vec=X_grid, y_vec=self.X_ref)
                return self.model.decision_function(K_grid)

        qsvm_wrapper = QuantumSVCWrapper(qsvm, qkernel, X_train_q)
        plot_qsvm_decision_boundary(
            qsvc=qsvm_wrapper,
            X=X_train_q,
            y=y_train,
            title=f"QSVM Projected Decision Boundary ({dataset_name}, {pca_tag}, {fm_name})",
            filename=boundary_filename,
            output_dir=output_dir,
            do_pca=(X_train_q.shape[1] > 2),
            grid_steps=grid_steps,
            save=True,
            show=False,
        )

    total_plotting_runtime = round(time.perf_counter() - plot_start, 4)

    metrics = {
        "model": model_name,
        "dataset": dataset_name,
        "backend": backend_name,
        "accuracy": eval_res["accuracy"],
        "precision": eval_res["precision"],
        "recall": eval_res["recall"],
        "f1_score": eval_res["f1_score"],
        "train_accuracy": eval_res["train_accuracy"],
        "generalization_gap": eval_res["generalization_gap"],
        "training_runtime": eval_res["training_runtime"],
        "prediction_runtime": eval_res["prediction_runtime"],
        "plotting_runtime": total_plotting_runtime,
        "feasibility": eval_res["feasibility"],
        "memory_MB": eval_res["memory_MB"],
        "cpu_percent": eval_res["cpu_percent"],
        "support_vectors": eval_res["support_vectors"],
        "TP": eval_res["TP"],
        "FP": eval_res["FP"],
        "TN": eval_res["TN"],
        "FN": eval_res["FN"],
        "kernel": "precomputed",
        "C": C_val,
        "gamma": "N/A",
        "degree": 0,
        "split_ratio": split_ratio,
        "random_state": random_state,
        "pca_components": n_pca if n_pca is not None else 0,
        "n_train_samples": len(X_train_q),
        "n_test_samples": len(X_test_q),
        "num_qubits": eval_res["num_qubits"],
        "circuit_depth": eval_res["circuit_depth"],
        "feature_map": fm_name,
        "reps": reps,
        "entanglement": entanglement,
        "timestamp": run_timestamp,
    }

    log_results(metrics)

    print(f"\n=== Results for {model_name} ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    return metrics


if __name__ == "__main__":
    evaluate_quantum_wine_top6()
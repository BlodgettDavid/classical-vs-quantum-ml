# src/utils/quantum_pipeline.py
"""Shared helpers for Quantum SVM (QSVM) runners across Parity and Breast Cancer PCA."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
from qiskit.circuit.library import pauli_feature_map, zz_feature_map
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
from qiskit_machine_learning.kernels import FidelityQuantumKernel, FidelityStatevectorKernel
from qiskit_machine_learning.state_fidelities import ComputeUncompute
from sklearn.decomposition import PCA

from src.utils.config_loader import load_config
from src.utils.data_loader import load_dataset_by_key
from src.utils.quantum_visualizer import format_db_title


@dataclass(frozen=True)
class QuantumRunContext:
    run_timestamp: str
    label_suffix: str
    model_name: str
    output_dir: str
    project_root: str


def get_project_root() -> str:
    """Repository root two levels above src/utils/."""
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def resolve_quantum_runtime_config(
    cfg: Dict[str, Any],
    *,
    default_qubits: int = 4,
    default_backend_name: str = "CPU_Quantum_Simulator",
) -> Dict[str, Any]:
    """Normalizes quantum YAML templates into a consistent runtime dictionary."""
    if not isinstance(cfg, dict):
        raise ValueError("Quantum configuration must be a dictionary.")

    qparams = cfg.get("quantum_params") or {}
    if not isinstance(qparams, dict):
        raise ValueError("Config 'quantum_params' must be a dictionary.")

    num_qubits = int(qparams.get("num_qubits", cfg.get("num_qubits", default_qubits)))
    if num_qubits <= 0:
        raise ValueError(f"num_qubits must be positive, got {num_qubits}.")

    feature_maps = qparams.get("feature_maps")
    if isinstance(feature_maps, list) and feature_maps and isinstance(feature_maps[0], dict):
        fm_cfg = dict(feature_maps[0])
    else:
        fm_cfg = {
            "name": qparams.get("feature_map", cfg.get("feature_map", "ZZFeatureMap")),
            "reps": qparams.get("reps", cfg.get("reps", 1)),
            "entanglement": qparams.get("entanglement", cfg.get("entanglement", "full")),
        }

    reps = int(fm_cfg.get("reps", 1))
    if reps <= 0:
        raise ValueError(f"feature_map reps must be positive, got {reps}.")

    entanglement = fm_cfg.get("entanglement", "full")
    entanglement_str = str(entanglement) if entanglement is not None else "full"

    fm_cfg["name"] = str(fm_cfg.get("name") or "ZZFeatureMap")
    fm_cfg["reps"] = reps
    fm_cfg["entanglement"] = entanglement_str

    backend_cfg = cfg.get("backend_config")
    backend_label = str(qparams.get("backend", cfg.get("backend", default_backend_name)))
    resolved_backend_cfg = (
        dict(backend_cfg)
        if isinstance(backend_cfg, dict) and backend_cfg
        else {"type": "statevector", "backend": backend_label}
    )
    backend_type = str(resolved_backend_cfg.get("type", "statevector"))

    return {
        "num_qubits": num_qubits,
        "feature_map_config": fm_cfg,
        "feature_map_name": fm_cfg["name"],
        "reps": fm_cfg["reps"],
        "entanglement": fm_cfg["entanglement"],
        "backend_config": resolved_backend_cfg,
        "backend_type": backend_type,
        "backend_label": str(resolved_backend_cfg.get("backend", backend_label)),
    }


def generate_parity_32_samples(num_bits: int = 4) -> Tuple[np.ndarray, np.ndarray]:
    """Generates a balanced 32-sample parity dataset matching Phase 1's sample count."""
    base_X = np.array(list(product([0, 1], repeat=num_bits)))
    base_y = np.sum(base_X, axis=1) % 2
    return np.vstack([base_X, base_X]), np.concatenate([base_y, base_y])


def load_quantum_dataset(
    dataset_name: str,
    *,
    num_bits: int = 4,
    allow_parity_fallback: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Loads (X, y) via load_dataset_by_key with optional parity fallback."""
    try:
        X, y = load_dataset_by_key(dataset_name)
        return np.asarray(X), np.asarray(y)
    except FileNotFoundError:
        if allow_parity_fallback:
            return generate_parity_32_samples(num_bits=num_bits)
        raise


def build_feature_map(fm_config: Dict[str, Any], num_qubits: int):
    """Builds a Qiskit feature map from a normalized feature_map_config dict."""
    name = fm_config["name"]
    reps = fm_config.get("reps", 1)
    entanglement = fm_config.get("entanglement", "full")

    if name == "ZZFeatureMap":
        return zz_feature_map(
            feature_dimension=num_qubits,
            reps=reps,
            entanglement=entanglement,
        )
    if name == "PauliFeatureMap":
        return pauli_feature_map(
            feature_dimension=num_qubits,
            reps=reps,
            entanglement=entanglement,
            paulis=fm_config.get("paulis", ["Z", "ZZ"]),
        )
    raise ValueError(f"Unsupported feature map: {name}")


def get_quantum_kernel(feature_map, backend_config: Optional[Dict[str, Any]]):
    """Constructs a statevector or AerSamplerV2 fidelity quantum kernel."""
    cfg = backend_config or {"type": "statevector"}
    shots = cfg.get("shots", None)

    if cfg.get("type", "statevector") == "statevector" or shots is None:
        return FidelityStatevectorKernel(feature_map=feature_map)

    backend = AerSimulator()
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend)
    sampler = AerSamplerV2.from_backend(backend, default_shots=int(shots))
    fidelity = ComputeUncompute(sampler=sampler, pass_manager=pm)
    return FidelityQuantumKernel(feature_map=feature_map, fidelity=fidelity)


def resolve_quantum_run_context(
    *,
    runner_name: str,
    dataset_label: str,
    stage_label: Optional[str] = None,
    timestamp: Optional[str] = None,
    output_dir: Optional[str] = None,
) -> QuantumRunContext:
    """Computes synchronized UTC timestamp, model label, and plots/runs vs sweeps path."""
    project_root = get_project_root()
    run_timestamp = timestamp or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")

    if stage_label:
        label_suffix = f"_{stage_label}"
        model_name = f"{runner_name}_{dataset_label}_{stage_label}"
        subdir = "sweeps"
    else:
        label_suffix = "_baseline"
        model_name = f"{runner_name}_{dataset_label}"
        subdir = "runs"

    resolved_dir = output_dir or os.path.join(
        project_root, "plots", subdir, "quantum", runner_name, run_timestamp
    )
    os.makedirs(resolved_dir, exist_ok=True)

    return QuantumRunContext(
        run_timestamp=run_timestamp,
        label_suffix=label_suffix,
        model_name=model_name,
        output_dir=resolved_dir,
        project_root=project_root,
    )


def build_quantum_metrics(
    eval_res: Dict[str, Any],
    *,
    model_name: str,
    dataset: str,
    backend_type: str,
    C_val: float,
    gamma: Any = "N/A",
    degree: int = 0,
    split_ratio: float,
    random_state: int,
    scale_data: bool,
    pca_components: Any,
    n_train_samples: int,
    n_test_samples: int,
    feature_map_name: str,
    reps: int,
    entanglement: str,
    plotting_runtime: float,
    run_timestamp: str,
) -> Dict[str, Any]:
    """Assembles a metrics dictionary aligned with logger.FIELDNAMES."""
    gamma_str = "N/A" if gamma is None or str(gamma).strip() == "" else str(gamma)
    pca_value = "N/A" if pca_components is None else pca_components

    return {
        "model": model_name,
        "dataset": dataset,
        "backend": backend_type,
        "accuracy": eval_res["accuracy"],
        "precision": eval_res["precision"],
        "recall": eval_res["recall"],
        "f1_score": eval_res["f1_score"],
        "train_accuracy": eval_res["train_accuracy"],
        "generalization_gap": eval_res["generalization_gap"],
        "training_runtime": eval_res["training_runtime"],
        "prediction_runtime": eval_res["prediction_runtime"],
        "plotting_runtime": round(float(plotting_runtime), 4),
        "feasibility": eval_res["feasibility"],
        "memory_MB": eval_res["memory_MB"],
        "cpu_percent": eval_res["cpu_percent"],
        "support_vectors": eval_res["support_vectors"],
        "TP": eval_res["TP"],
        "FP": eval_res["FP"],
        "TN": eval_res["TN"],
        "FN": eval_res["FN"],
        "kernel": "quantum_kernel",
        "C": float(C_val),
        "gamma": gamma_str,
        "degree": int(degree),
        "split_ratio": float(split_ratio),
        "random_state": int(random_state),
        "scale_data": bool(scale_data),
        "pca_components": pca_value,
        "n_train_samples": int(n_train_samples),
        "n_test_samples": int(n_test_samples),
        "num_qubits": eval_res["num_qubits"],
        "circuit_depth": eval_res["circuit_depth"],
        "feature_map": feature_map_name,
        "reps": int(reps),
        "entanglement": str(entanglement),
        "timestamp": run_timestamp,
    }


class QuantumSVCWrapper:
    """Adapter allowing a precomputed-kernel SVC to predict/score on raw grids."""

    def __init__(self, model, kernel, X_train: np.ndarray, *, input_transform=None):
        self.model = model
        self.kernel = kernel
        self.X_train = np.asarray(X_train)
        self.input_transform = input_transform

    def _transform_inputs(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X)
        if self.input_transform is not None:
            return np.asarray(self.input_transform(arr))
        return arr

    def decision_function(self, X_grid: np.ndarray) -> np.ndarray:
        X_train_eval = self._transform_inputs(self.X_train)
        X_grid_eval = self._transform_inputs(X_grid)
        K_grid = self.kernel.evaluate(x_vec=X_grid_eval, y_vec=X_train_eval)
        return self.model.decision_function(K_grid)

    def predict(self, X_grid: np.ndarray) -> np.ndarray:
        grid = np.asarray(X_grid)
        classes = getattr(self.model, "classes_", None)
        if classes is not None and len(classes) == 1:
            return np.full(grid.shape[0], classes[0])

        scores = self.decision_function(grid)
        scores_arr = np.asarray(scores)
        if classes is not None:
            if len(classes) == 2 and scores_arr.ndim == 1:
                return np.where(scores_arr >= 0, classes[1], classes[0])
            if scores_arr.ndim == 2:
                return classes[np.argmax(scores_arr, axis=1)]
        return (scores_arr >= 0).astype(int)


def build_quantum_2d_boundary_inputs(
    *,
    qsvm,
    qkernel,
    X_plot: np.ndarray,
    base_title: str,
    random_state: int,
    pre_pca_components: Optional[int] = None,
) -> Tuple[np.ndarray, Optional[QuantumSVCWrapper], str]:
    """Projects plotting features to 2D if needed and builds wrapper + provenance title."""
    X_arr = np.asarray(X_plot)
    trained_dims = X_arr.shape[1]
    X_2d = (
        PCA(n_components=2, random_state=random_state).fit_transform(X_arr)
        if trained_dims > 2
        else X_arr
    )
    wrapper: Optional[QuantumSVCWrapper] = (
        QuantumSVCWrapper(qsvm, qkernel, X_2d) if trained_dims <= 2 else None
    )
    title = format_db_title(
        base_title,
        trained_dims=trained_dims,
        plot_dims=2,
        pre_pca_components=pre_pca_components,
    )
    return X_2d, wrapper, title


def load_quantum_config(config_name: str, required_keys: Tuple[str, ...]) -> Dict[str, Any]:
    """Loads a quantum template from config/templates/ and checks required keys."""
    cfg = load_config(config_name)
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping for {config_name}, got {type(cfg).__name__}.")
    missing = [k for k in required_keys if k not in cfg or cfg[k] is None]
    if missing:
        raise KeyError(f"Missing required keys in {config_name}: {missing}")
    return cfg
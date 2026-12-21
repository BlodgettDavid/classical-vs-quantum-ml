from typing import Any, Mapping, Optional
import numpy as np
from sklearn.metrics.pairwise import (
    linear_kernel,
    polynomial_kernel,
    rbf_kernel,
    sigmoid_kernel,
)
from sklearn.svm import SVC


def build_svc_kwargs(
    *,
    kernel: str,
    C: float,
    gamma: Any,
    random_state: int,
    degree: int = 0,
) -> dict:
    kwargs = {
        "kernel": kernel,
        "C": float(C),
        "gamma": gamma,
        "random_state": random_state,
    }
    if kernel == "poly":
        kwargs["degree"] = degree
    return kwargs


def resolve_gamma(gamma: Any, X_train: Any) -> float:
    arr = np.asarray(X_train)
    if arr.ndim != 2 or arr.shape[1] == 0:
        raise ValueError("X_train must be a non-empty 2D array for gamma resolution.")
    n_features = arr.shape[1]

    if gamma == "scale":
        train_var = float(arr.var())
        if train_var == 0.0:
            raise ValueError("Cannot compute gamma='scale' when X_train variance is zero.")
        return 1.0 / (n_features * train_var)
    if gamma == "auto":
        return 1.0 / n_features
    if isinstance(gamma, (int, float)) and not isinstance(gamma, bool):
        return float(gamma)
    raise ValueError(f"Unsupported gamma value '{gamma}' for Gram matrix calculation.")


def compute_gram_matrix(
    X_train: Any,
    *,
    kernel: str,
    gamma: Any,
    degree: int = 0,
    coef0: float = 0.0,
) -> np.ndarray:
    arr = np.asarray(X_train)
    gamma_resolved = resolve_gamma(gamma, arr)

    if kernel == "linear":
        return linear_kernel(arr, arr)
    if kernel == "poly":
        return polynomial_kernel(arr, arr, degree=degree, gamma=gamma_resolved, coef0=coef0)
    if kernel == "rbf":
        return rbf_kernel(arr, arr, gamma=gamma_resolved)
    if kernel == "sigmoid":
        return sigmoid_kernel(arr, arr, gamma=gamma_resolved, coef0=coef0)
    raise ValueError(f"Unsupported kernel '{kernel}' for Gram matrix calculation.")


def build_classical_metrics(
    eval_metrics: Mapping[str, Any],
    *,
    model_name: str,
    dataset: str,
    kernel: str,
    C: float,
    gamma: Any,
    degree: int,
    split_ratio: float,
    random_state: int,
    scale_data: bool,
    pca_components: Optional[int],
    n_train_samples: int,
    n_test_samples: int,
    plotting_runtime: float,
    timestamp: str,
    backend: str = "CPU_Classical",
) -> dict:
    train_acc = float(eval_metrics.get("train_accuracy", 0.0))
    test_acc = float(eval_metrics.get("accuracy", 0.0))

    return {
        "model": model_name,
        "dataset": dataset,
        "backend": backend,
        "accuracy": round(test_acc, 4),
        "precision": round(float(eval_metrics.get("precision", 0.0)), 4),
        "recall": round(float(eval_metrics.get("recall", 0.0)), 4),
        "f1_score": round(float(eval_metrics.get("f1_score", 0.0)), 4),
        "train_accuracy": round(train_acc, 4),
        "generalization_gap": round(train_acc - test_acc, 4),
        "training_runtime": round(float(eval_metrics.get("training_runtime", 0.0)), 4),
        "prediction_runtime": round(float(eval_metrics.get("prediction_runtime", 0.0)), 4),
        "plotting_runtime": round(float(plotting_runtime), 4),
        "feasibility": True,
        "memory_MB": round(float(eval_metrics.get("memory_MB", 0.0)), 2),
        "cpu_percent": round(float(eval_metrics.get("cpu_percent", 0.0)), 2),
        "support_vectors": int(eval_metrics.get("support_vectors", 0)),
        "TP": int(eval_metrics.get("TP", 0)),
        "FP": int(eval_metrics.get("FP", 0)),
        "TN": int(eval_metrics.get("TN", 0)),
        "FN": int(eval_metrics.get("FN", 0)),
        "kernel": kernel,
        "C": float(C),
        "gamma": str(gamma),
        "degree": degree if kernel == "poly" else 0,
        "split_ratio": split_ratio,
        "random_state": random_state,
        "scale_data": scale_data,
        "pca_components": pca_components,
        "n_train_samples": int(n_train_samples),
        "n_test_samples": int(n_test_samples),
        "num_qubits": 0,
        "circuit_depth": 0,
        "feature_map": "N/A",
        "reps": 0,
        "entanglement": "N/A",
        "timestamp": timestamp,
    }


def create_svc(**kwargs) -> SVC:
    return SVC(**build_svc_kwargs(**kwargs))
# src/phase1/SVM_wine_top6.py
# Phase 1: Classical SVM benchmark on wine_top6 Dataset (6 features, no PCA by default)

import os
import sys
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC

ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
SRC_PATH = os.path.abspath(os.path.join(ROOT_DIR, ".."))
if SRC_PATH not in sys.path:
    sys.path.insert(0, SRC_PATH)

from utils.config_loader import load_config
from utils.data_loader import load_dataset_from_config
from utils.classical_evaluator import evaluate_model
from utils.logger import log_results
from utils.classical_visualizer import (
    plot_kernel_matrix,
    plot_confusion_matrix,
    plot_projected_decision_boundary,
)

TEMPLATE_CONFIG_NAME = "templates/classical_svm_wine_top6.yaml"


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


def _compute_classical_kernel_matrix(
    X_a: np.ndarray,
    X_b: np.ndarray,
    kernel: str,
    gamma_param,
    degree: int,
    n_features: int,
) -> np.ndarray:
    if kernel == "linear":
        return X_a @ X_b.T
    if kernel == "poly":
        if isinstance(gamma_param, str):
            if gamma_param == "scale":
                var = X_a.var() if X_a.var() > 0 else 1.0
                gamma_val = 1.0 / (n_features * var)
            elif gamma_param == "auto":
                gamma_val = 1.0 / max(n_features, 1)
            else:
                gamma_val = 1.0 / max(n_features, 1)
        else:
            gamma_val = float(gamma_param)
        return (gamma_val * (X_a @ X_b.T) + 1.0) ** degree
    if kernel == "rbf":
        if isinstance(gamma_param, str):
            if gamma_param == "scale":
                var = X_a.var() if X_a.var() > 0 else 1.0
                gamma_val = 1.0 / (n_features * var)
            elif gamma_param == "auto":
                gamma_val = 1.0 / max(n_features, 1)
            else:
                gamma_val = 1.0 / max(n_features, 1)
        else:
            gamma_val = float(gamma_param)
        sq_dists = (
            np.sum(X_a ** 2, axis=1, keepdims=True)
            + np.sum(X_b ** 2, axis=1, keepdims=True).T
            - 2.0 * (X_a @ X_b.T)
        )
        sq_dists = np.maximum(sq_dists, 0.0)
        return np.exp(-gamma_val * sq_dists)
    raise ValueError(f"Unsupported classical kernel for matrix visualization: {kernel}")


def evaluate_classical_wine_top6(
    config_name: str = TEMPLATE_CONFIG_NAME,
    timestamp: str | None = None,
    output_dir: str | None = None,
    plot_boundary: bool = True,
    grid_steps: int = 25,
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

    svm_params = cfg.get("svm_params", {})
    kernel = str(svm_params.get("kernel", "rbf"))
    C_val = float(svm_params.get("C", 1.0))
    gamma_val = svm_params.get("gamma", "scale")
    degree = int(svm_params.get("degree", 3))

    model = SVC(kernel=kernel, C=C_val, gamma=gamma_val, degree=degree)
    model_name = f"SVM_{dataset_name}_{kernel.upper()}"
    run_timestamp = timestamp if timestamp else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")

    if not output_dir:
        output_dir = os.path.join(
            ROOT_DIR, "..", "..", "plots", "runs", "classical", "SVM_wine_top6", run_timestamp
        )
    os.makedirs(output_dir, exist_ok=True)

    print(
        f"\n--- Running {model_name} on {dataset_name} "
        f"(kernel={kernel}, C={C_val}, gamma={gamma_val}, PCA={n_pca or 0}) [Run: {run_timestamp}] ---"
    )

    eval_res = evaluate_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        label=model_name,
    )

    plot_start = time.perf_counter()
    pca_tag = f"pca{n_pca}" if n_pca is not None else "pca0"
    kernel_filename = f"svm_{dataset_name}_{pca_tag}_{kernel}_kernel_{run_timestamp}.png"
    cm_filename = f"svm_{dataset_name}_{pca_tag}_{kernel}_cm_{run_timestamp}.png"

    K_train = _compute_classical_kernel_matrix(
        X_train, X_train, kernel=kernel, gamma_param=gamma_val, degree=degree, n_features=X_train.shape[1]
    )
    plot_kernel_matrix(
        K_train,
        title=f"Classical Kernel Matrix ({dataset_name}, {pca_tag}, {kernel})",
        filename=kernel_filename,
        output_dir=output_dir,
        save=True,
        show=False,
    )

    y_pred = eval_res.get("y_pred")
    if y_pred is None:
        y_pred = model.predict(X_test)

    plot_confusion_matrix(
        y_true=y_test,
        y_pred=y_pred,
        title=f"Classical Confusion Matrix ({dataset_name}, {pca_tag}, {kernel})",
        filename=cm_filename,
        output_dir=output_dir,
        save=True,
        show=False,
    )

    boundary_runtime = 0.0
    if plot_boundary:
        boundary_path = os.path.join(
            output_dir, f"svm_{dataset_name}_{pca_tag}_{kernel}_boundary_{run_timestamp}.png"
        )
        _, boundary_runtime = plot_projected_decision_boundary(
            model=model,
            X=X_train,
            y=y_train,
            title=f"Classical SVM Decision Boundary ({dataset_name}, {pca_tag}, {kernel})",
            save=True,
            show=False,
            filename=boundary_path,
            do_pca=(X_train.shape[1] > 2),
            grid_steps=grid_steps,
        )

    total_plotting_runtime = round((time.perf_counter() - plot_start) + float(boundary_runtime or 0.0), 4)

    n_sv = eval_res.get("support_vectors")
    if n_sv is None and hasattr(model, "n_support_"):
        n_sv = int(np.sum(model.n_support_))

    metrics = {
        "model": model_name,
        "dataset": dataset_name,
        "backend": "CPU_Classical_SVC",
        "accuracy": eval_res["accuracy"],
        "precision": eval_res["precision"],
        "recall": eval_res["recall"],
        "f1_score": eval_res["f1_score"],
        "train_accuracy": eval_res["train_accuracy"],
        "generalization_gap": eval_res["generalization_gap"],
        "training_runtime": eval_res["training_runtime"],
        "prediction_runtime": eval_res["prediction_runtime"],
        "plotting_runtime": total_plotting_runtime,
        "feasibility": eval_res.get("feasibility", True),
        "memory_MB": eval_res.get("memory_MB", 0.0),
        "cpu_percent": eval_res.get("cpu_percent", 0.0),
        "support_vectors": n_sv,
        "TP": eval_res["TP"],
        "FP": eval_res["FP"],
        "TN": eval_res["TN"],
        "FN": eval_res["FN"],
        "kernel": kernel,
        "C": C_val,
        "gamma": gamma_val,
        "degree": degree,
        "split_ratio": split_ratio,
        "random_state": random_state,
        "pca_components": n_pca if n_pca is not None else 0,
        "n_train_samples": len(X_train),
        "n_test_samples": len(X_test),
        "num_qubits": 0,
        "circuit_depth": 0,
        "feature_map": "N/A",
        "reps": 0,
        "entanglement": "N/A",
        "timestamp": run_timestamp,
    }

    log_results(metrics)

    print(f"\n=== Results for {model_name} ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    return metrics


if __name__ == "__main__":
    evaluate_classical_wine_top6()
# src/phase1/SVM_BreastCancer_PCA.py

import os
import sys
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import (
    linear_kernel,
    polynomial_kernel,
    rbf_kernel,
    sigmoid_kernel,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Setup repository paths
ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
SRC_PATH = os.path.join(ROOT_DIR, "..", "..", "src")
if os.path.abspath(SRC_PATH) not in sys.path:
    sys.path.append(os.path.abspath(SRC_PATH))

from utils.classical_evaluator import evaluate_model
from utils.classical_visualizer import (
    plot_confusion_matrix,
    plot_kernel_matrix,
    plot_projected_decision_boundary,
)
from utils.config_loader import load_config
from utils.logger import log_results

REQUIRED_TOP_KEYS = (
    "dataset_name",
    "split_ratio",
    "random_state",
    "scale_data",
    "pca_components",
    "svm_params",
)

REQUIRED_SVM_PARAM_KEYS = (
    "kernel",
    "C",
    "gamma",
    "degree",
)


def _validate_and_unpack_config(cfg: dict) -> dict:
    if not isinstance(cfg, dict):
        raise ValueError("Loaded configuration must be a mapping/dictionary.")

    missing_top = [k for k in REQUIRED_TOP_KEYS if k not in cfg]
    if missing_top:
        raise KeyError(f"Missing required top-level config keys: {missing_top}")

    dataset = cfg["dataset_name"]
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("Config 'dataset_name' must be a non-empty string.")

    split_ratio = cfg["split_ratio"]
    if isinstance(split_ratio, bool) or not isinstance(split_ratio, (int, float)) or not (0.0 < split_ratio < 1.0):
        raise ValueError("Config 'split_ratio' must be a number strictly between 0 and 1.")

    random_state = cfg["random_state"]
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError("Config 'random_state' must be an integer.")

    scale_data = cfg["scale_data"]
    if not isinstance(scale_data, bool):
        raise ValueError("Config 'scale_data' must be a boolean.")

    pca_components = cfg["pca_components"]
    if not isinstance(pca_components, list) or len(pca_components) == 0:
        raise ValueError("Config 'pca_components' must be a non-empty list.")

    svm_params = cfg["svm_params"]
    if not isinstance(svm_params, dict):
        raise ValueError("Config 'svm_params' must be a dictionary.")

    missing_svm = [k for k in REQUIRED_SVM_PARAM_KEYS if k not in svm_params]
    if missing_svm:
        raise KeyError(f"Missing required 'svm_params' keys: {missing_svm}")

    c_default = svm_params["C"]
    if isinstance(c_default, bool) or not isinstance(c_default, (int, float)) or c_default <= 0:
        raise ValueError("Config 'svm_params.C' must be a positive number.")

    degree = svm_params["degree"]
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
        raise ValueError("Config 'svm_params.degree' must be a positive integer.")

    kernel = svm_params["kernel"]
    if not isinstance(kernel, str) or not kernel.strip():
        raise ValueError("Config 'svm_params.kernel' must be a non-empty string.")

    return {
        "dataset_name": dataset,
        "split_ratio": float(split_ratio),
        "random_state": random_state,
        "scale_data": scale_data,
        "pca_components": pca_components,
        "svm_params": svm_params,
        "kernel": kernel,
        "C": float(c_default),
        "gamma": svm_params["gamma"],
        "degree": degree,
    }


def evaluate_breast_cancer_experiment(
    n_components: int = 2,
    C_val: float = None,
    gamma_val=None,
    stage_label: str = None,
    timestamp: str = None,
    output_dir: str = None,
) -> dict:
    # 1. Load and validate configuration from classical_svm_breastcancer.yaml
    raw_cfg = load_config("classical_svm_breastcancer.yaml")
    parsed_cfg = _validate_and_unpack_config(raw_cfg)

    dataset = parsed_cfg["dataset_name"]
    data_dir = os.path.join(ROOT_DIR, "..", "..", "data")
    data_path = os.path.join(data_dir, f"{dataset}.csv")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Breast cancer dataset not found at: {data_path}")

    df = pd.read_csv(data_path)

    target_col = "target" if "target" in df.columns else df.columns[-1]
    X = df.drop(columns=[target_col]).values
    y = df[target_col].values

    split_ratio = parsed_cfg["split_ratio"]
    random_state = parsed_cfg["random_state"]
    scale_data = parsed_cfg["scale_data"]

    kernel = parsed_cfg["kernel"]
    degree = parsed_cfg["degree"]

    C_val = float(C_val if C_val is not None else parsed_cfg["C"])
    gamma_val = gamma_val if gamma_val is not None else parsed_cfg["gamma"]

    viz_cfg = raw_cfg.get("visualization") if isinstance(raw_cfg.get("visualization"), dict) else {}
    grid_steps = viz_cfg.get("grid_steps", 100)

    label_suffix = f"_{stage_label}" if stage_label else "_baseline"
    model_name = f"SVM_BreastCancer_PCA{label_suffix}"

    print(f"\n--- Running Classical SVM on {dataset} (PCA={n_components}, C={C_val}) ---")

    # 2. Train / Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=split_ratio, random_state=random_state, stratify=y
    )

    # 3. Scaling and Dimensionality Reduction
    if scale_data:
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

    pca = PCA(n_components=n_components, random_state=random_state)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)

    # 4. Instantiate and evaluate Classical SVM
    svc_kwargs = {
        "kernel": kernel,
        "C": C_val,
        "gamma": gamma_val,
        "random_state": random_state,
    }
    if kernel == "poly":
        svc_kwargs["degree"] = degree
    model = SVC(**svc_kwargs)

    eval_metrics, y_pred = evaluate_model(
        model,
        X_train_pca,
        y_train,
        X_test_pca,
        y_test,
        label=model_name,
        return_predictions=True,
    )

    # 5. Generate visualizations routed to timestamped directory under plots/runs/classical
    run_timestamp = timestamp if timestamp else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")

    if not output_dir:
        output_dir = os.path.join(
            ROOT_DIR, "..", "..", "plots", "runs", "classical", "SVM_BreastCancer_PCA", run_timestamp
        )
    os.makedirs(output_dir, exist_ok=True)

    plot_start_time = time.perf_counter()

    boundary_filename = f"svm_{dataset}{label_suffix}_pca{n_components}_{kernel}_boundary_{run_timestamp}.png"
    plot_projected_decision_boundary(
        model,
        X_test_pca,
        y_test,
        title=f"Classical SVM Breast Cancer ({n_components}D PCA, {kernel.upper()} kernel)",
        save=True,
        show=False,
        filename=boundary_filename,
        do_pca=(n_components > 2),
        grid_steps=grid_steps,
        output_dir=output_dir,
    )

    X_train_arr = np.asarray(X_train_pca)
    n_features = X_train_arr.shape[1]
    if gamma_val == "scale":
        train_var = float(X_train_arr.var())
        if train_var == 0.0:
            raise ValueError("Cannot compute gamma='scale' when X_train_pca variance is zero.")
        gamma_resolved = 1.0 / (n_features * train_var)
    elif gamma_val == "auto":
        gamma_resolved = 1.0 / n_features
    elif isinstance(gamma_val, (int, float)) and not isinstance(gamma_val, bool):
        gamma_resolved = float(gamma_val)
    else:
        raise ValueError(f"Unsupported gamma value '{gamma_val}' for Gram matrix calculation.")

    if kernel == "linear":
        gram_matrix = linear_kernel(X_train_arr, X_train_arr)
    elif kernel == "poly":
        gram_matrix = polynomial_kernel(
            X_train_arr,
            X_train_arr,
            degree=degree,
            gamma=gamma_resolved,
            coef0=0,
        )
    elif kernel == "rbf":
        gram_matrix = rbf_kernel(X_train_arr, X_train_arr, gamma=gamma_resolved)
    elif kernel == "sigmoid":
        gram_matrix = sigmoid_kernel(
            X_train_arr,
            X_train_arr,
            gamma=gamma_resolved,
            coef0=0,
        )
    else:
        raise ValueError(f"Unsupported kernel '{kernel}' for Gram matrix calculation.")

    kernel_filename = f"svm_{dataset}{label_suffix}_pca{n_components}_{kernel}_kernel_{run_timestamp}.png"
    plot_kernel_matrix(
        gram_matrix,
        title=f"Classical Kernel Matrix ({dataset.upper()} PCA{n_components}, {kernel.upper()} kernel)",
        save=True,
        show=False,
        filename=kernel_filename,
        output_dir=output_dir,
    )

    cm_filename = f"svm_{dataset}{label_suffix}_pca{n_components}_{kernel}_cm_{run_timestamp}.png"
    plot_confusion_matrix(
        y_test,
        y_pred,
        title=f"Confusion Matrix ({dataset.upper()} PCA{n_components}, {kernel.upper()} kernel)",
        save=True,
        show=False,
        filename=cm_filename,
        output_dir=output_dir,
    )

    total_plotting_runtime = round(time.perf_counter() - plot_start_time, 4)

    # 6. Construct enriched metrics dictionary aligned with FIELDNAMES
    train_acc = eval_metrics.get("train_accuracy", 0.0)
    test_acc = eval_metrics.get("accuracy", 0.0)
    metrics = {
        "model": model_name,
        "dataset": f"{dataset}_pca{n_components}",
        "backend": "CPU_Classical",
        "accuracy": round(test_acc, 4),
        "precision": round(eval_metrics.get("precision", 0.0), 4),
        "recall": round(eval_metrics.get("recall", 0.0), 4),
        "f1_score": round(eval_metrics.get("f1_score", 0.0), 4),
        "train_accuracy": round(train_acc, 4),
        "generalization_gap": round(train_acc - test_acc, 4),
        "training_runtime": round(eval_metrics.get("training_runtime", 0.0), 4),
        "prediction_runtime": round(eval_metrics.get("prediction_runtime", 0.0), 4),
        "plotting_runtime": total_plotting_runtime,
        "feasibility": True,
        "memory_MB": round(eval_metrics.get("memory_MB", 0.0), 2),
        "cpu_percent": round(eval_metrics.get("cpu_percent", 0.0), 2),
        "support_vectors": int(eval_metrics.get("support_vectors", 0)),
        "TP": int(eval_metrics.get("TP", 0)),
        "FP": int(eval_metrics.get("FP", 0)),
        "TN": int(eval_metrics.get("TN", 0)),
        "FN": int(eval_metrics.get("FN", 0)),
        "kernel": kernel,
        "C": C_val,
        "gamma": str(gamma_val),
        "degree": degree if kernel == "poly" else 0,
        "split_ratio": split_ratio,
        "random_state": random_state,
        "scale_data": scale_data,
        "pca_components": n_components,
        "n_train_samples": len(X_train_pca),
        "n_test_samples": len(X_test_pca),
        "num_qubits": 0,
        "circuit_depth": 0,
        "feature_map": "N/A",
        "reps": 0,
        "entanglement": "N/A",
        "timestamp": run_timestamp,
    }

    log_results(metrics)

    print(f"=== Results for {model_name} ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    return metrics


if __name__ == "__main__":
    print("\n--- Running Classical SVM Breast Cancer PCA Standalone ---")
    raw_cfg = load_config("classical_svm_breastcancer.yaml")
    parsed_cfg = _validate_and_unpack_config(raw_cfg)
    pca_list = parsed_cfg["pca_components"]
    default_pca = pca_list[0]
    evaluate_breast_cancer_experiment(n_components=default_pca)
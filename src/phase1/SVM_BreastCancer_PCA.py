# src/phase1/SVM_BreastCancer_PCA.py

import os
import sys
import time
from datetime import datetime, timezone
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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
from utils.logger import log_results


def evaluate_breast_cancer_experiment(
    n_components: int = None,
    C_val: float = None,
    gamma_val=None,
    stage_label: str = None,
    timestamp: str = None,
    output_dir: str = None,
) -> dict:
    # 1. Load and validate configuration from classical_svm_breastcancer.yaml
    raw_cfg = load_config("classical_svm_breastcancer.yaml")
    parsed_cfg = validate_classical_svm_config(raw_cfg)

    if n_components is None:
        pca_list = parsed_cfg.get("pca_components")
        if not isinstance(pca_list, list) or len(pca_list) == 0:
            raise ValueError("Config 'pca_components' must be a non-empty list.")
        default_pca = pca_list[0]
        if isinstance(default_pca, bool) or not isinstance(default_pca, int) or default_pca < 1:
            raise ValueError("Config 'pca_components[0]' must be a positive integer.")
        n_components = default_pca
    else:
        if isinstance(n_components, bool) or not isinstance(n_components, int) or n_components < 1:
            raise ValueError("'n_components' must be a positive integer.")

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
    model = create_svc(
        kernel=kernel,
        C=C_val,
        gamma=gamma_val,
        random_state=random_state,
        degree=degree,
    )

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

    gram_matrix = compute_gram_matrix(
        X_train_pca,
        kernel=kernel,
        gamma=gamma_val,
        degree=degree,
        coef0=0.0,
    )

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
    metrics = build_classical_metrics(
        eval_metrics,
        model_name=model_name,
        dataset=f"{dataset}_pca{n_components}",
        kernel=kernel,
        C=C_val,
        gamma=gamma_val,
        degree=degree,
        split_ratio=split_ratio,
        random_state=random_state,
        scale_data=scale_data,
        pca_components=n_components,
        n_train_samples=len(X_train_pca),
        n_test_samples=len(X_test_pca),
        plotting_runtime=total_plotting_runtime,
        timestamp=run_timestamp,
    )

    log_results(metrics)

    print(f"=== Results for {model_name} ===")
    for k, v in metrics.items():
        print(f"{k}: {v}")

    return metrics


if __name__ == "__main__":
    print("\n--- Running Classical SVM Breast Cancer PCA Standalone ---")
    evaluate_breast_cancer_experiment()
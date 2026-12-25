import numpy as np
import pytest
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.utils.classical_evaluator import evaluate_model
from src.utils.classical_pipeline import build_classical_metrics, create_svc
from src.utils.classical_visualizer import (
    plot_confusion_matrix,
    plot_kernel_matrix,
    plot_projected_decision_boundary,
)
from src.utils.config_loader import load_config, validate_classical_svm_config
from src.utils.data_loader import load_dataset_by_key
from src.utils.logger import FIELDNAMES


@pytest.mark.parametrize("kernel", ["rbf", "linear", "poly"])
@pytest.mark.parametrize("C", [0.1, 1.0, 10.0])
def test_classical_svc_kernels_and_c_shapes(kernel, C):
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(24, 4))
    y_train = np.array([0, 1] * 12)
    X_test = rng.normal(size=(8, 4))

    clf = SVC(kernel=kernel, C=C, gamma="scale")
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    assert preds.shape == (8,)
    assert set(np.unique(preds)).issubset({0, 1})


@pytest.mark.parametrize("gamma", ["scale", "auto", 0.5])
def test_classical_svc_gamma_handling(gamma):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(20, 3))
    y = np.array([0, 1] * 10)

    clf = SVC(kernel="rbf", C=1.0, gamma=gamma)
    clf.fit(X, y)
    scores = clf.decision_function(X[:6])
    preds = clf.predict(X[:6])

    assert scores.shape == (6,)
    assert preds.shape == (6,)


def test_classical_parity_template_and_dataset_smoke():
    raw_cfg = load_config("config/templates/classical_svm_parity.yaml")
    cfg = validate_classical_svm_config(raw_cfg)
    X, y = load_dataset_by_key(cfg["dataset_name"])

    assert X.ndim == 2 and X.shape[0] == len(y)

    n_train = min(12, len(X) // 2)
    n_test = min(4, len(X) - n_train)
    assert n_train >= 2 and n_test >= 1

    clf = create_svc(
        kernel=cfg["kernel"],
        C=cfg["C"],
        gamma=cfg["gamma"],
        random_state=cfg["random_state"],
        degree=cfg["degree"],
    )
    eval_metrics, preds = evaluate_model(
        clf,
        X[:n_train],
        y[:n_train],
        X[n_train : n_train + n_test],
        y[n_train : n_train + n_test],
        label="smoke_parity",
        return_predictions=True,
    )

    row = build_classical_metrics(
        eval_metrics,
        model_name="smoke_parity",
        dataset=cfg["dataset_name"],
        kernel=cfg["kernel"],
        C=cfg["C"],
        gamma=cfg["gamma"],
        degree=cfg["degree"],
        split_ratio=cfg["split_ratio"],
        random_state=cfg["random_state"],
        scale_data=cfg["scale_data"],
        pca_components=None,
        n_train_samples=n_train,
        n_test_samples=n_test,
        plotting_runtime=0.0,
        timestamp="2026-12-24T00-00-00Z",
    )
    assert preds.shape == (n_test,)
    assert list(row.keys()) == FIELDNAMES


def test_classical_breast_cancer_pca_scaling_parity():
    raw_cfg = load_config("config/templates/classical_svm_breastcancer.yaml")
    cfg = validate_classical_svm_config(raw_cfg)
    X, y = load_dataset_by_key(cfg["dataset_name"])

    n_components = cfg["pca_components"][0]
    scaler = StandardScaler()
    pca = PCA(n_components=n_components, random_state=cfg["random_state"])

    X_scaled = scaler.fit_transform(X)
    X_proj = pca.fit_transform(X_scaled)

    assert X_proj.shape == (X.shape[0], n_components)
    clf = create_svc(
        kernel=cfg["kernel"],
        C=cfg["C"],
        gamma=cfg["gamma"],
        random_state=cfg["random_state"],
        degree=cfg["degree"],
    )
    clf.fit(X_proj[:80], y[:80])
    preds = clf.predict(X_proj[80:100])
    assert preds.shape == (20,)


def test_classical_visualizer_headless_smoke(tmp_path):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(16, 2))
    y = np.array([0, 1] * 8)

    clf = create_svc(kernel="rbf", C=1.0, gamma="scale", random_state=42)
    clf.fit(X[:12], y[:12])
    preds = clf.predict(X[12:])

    boundary_path, runtime = plot_projected_decision_boundary(
        clf,
        X[12:],
        y[12:],
        title="Smoke Boundary",
        save=True,
        show=False,
        filename="smoke_boundary.png",
        do_pca=False,
        grid_steps=15,
        output_dir=str(tmp_path),
    )
    kernel_path = plot_kernel_matrix(
        np.eye(4),
        title="Smoke Kernel",
        save=True,
        show=False,
        filename="smoke_kernel.png",
        output_dir=str(tmp_path),
    )
    cm_path = plot_confusion_matrix(
        y[12:],
        preds,
        title="Smoke CM",
        save=True,
        show=False,
        filename="smoke_cm.png",
        output_dir=str(tmp_path),
    )

    assert runtime >= 0.0
    for p in (boundary_path, kernel_path, cm_path):
        assert (tmp_path / p.split("/")[-1]).is_file()
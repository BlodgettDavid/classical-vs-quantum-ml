import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.phase1.SVM_BreastCancer_PCA import evaluate_breast_cancer_experiment
from src.phase1.SVM_Parity import evaluate_parity_experiment
from src.utils.classical_evaluator import evaluate_model
from src.utils.classical_pipeline import (
    build_classical_metrics,
    build_svc_kwargs,
    compute_gram_matrix,
    create_svc,
    resolve_gamma,
)
from src.utils.config_loader import load_config, validate_classical_svm_config
from src.utils.data_loader import (
    _split_xy,
    dataset_to_filename,
    load_dataset_from_config,
    load_split_dataset,
)
from src.utils.logger import FIELDNAMES, _get_dataset_group, log_results


def _valid_classical_cfg() -> dict:
    return {
        "dataset_name": "parity4d_stressed",
        "split_ratio": 0.25,
        "random_state": 42,
        "scale_data": True,
        "pca_components": [2],
        "svm_params": {
            "kernel": "rbf",
            "C": 1.0,
            "gamma": "scale",
            "degree": 3,
        },
    }


def test_build_svc_kwargs_includes_degree_only_for_poly():
    rbf_kwargs = build_svc_kwargs(kernel="rbf", C=2, gamma="scale", random_state=7, degree=4)
    assert rbf_kwargs == {"kernel": "rbf", "C": 2.0, "gamma": "scale", "random_state": 7}
    assert "degree" not in rbf_kwargs

    poly_kwargs = build_svc_kwargs(kernel="poly", C=1.5, gamma="auto", random_state=7, degree=4)
    assert poly_kwargs["degree"] == 4


def test_resolve_gamma_modes_and_guards():
    X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    expected_scale = 1.0 / (X.shape[1] * float(X.var()))
    assert resolve_gamma("scale", X) == pytest.approx(expected_scale)
    assert resolve_gamma("auto", X) == pytest.approx(0.5)
    assert resolve_gamma(0.25, X) == 0.25

    with pytest.raises(ValueError, match="variance is zero"):
        resolve_gamma("scale", np.ones((4, 2)))

    with pytest.raises(ValueError, match="Unsupported gamma"):
        resolve_gamma(True, X)


def test_compute_gram_matrix_kernels_and_invalid_kernel():
    X = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    for kernel in ("linear", "poly", "rbf", "sigmoid"):
        gram = compute_gram_matrix(X, kernel=kernel, gamma="scale", degree=2)
        assert gram.shape == (3, 3)

    with pytest.raises(ValueError, match="Unsupported kernel"):
        compute_gram_matrix(X, kernel="cosine", gamma="scale")


def test_build_classical_metrics_alignment_and_defaults():
    eval_metrics = {
        "accuracy": 0.75,
        "precision": 0.8,
        "recall": 0.6,
        "f1_score": 0.6857,
        "train_accuracy": 0.95,
        "training_runtime": 0.01234,
        "prediction_runtime": 0.00123,
        "memory_MB": 12.345,
        "cpu_percent": 0.123,
        "support_vectors": 4,
        "TP": 3,
        "FP": 1,
        "TN": 3,
        "FN": 2,
    }
    row = build_classical_metrics(
        eval_metrics,
        model_name="SVM_Parity_test",
        dataset="parity4d_stressed",
        kernel="rbf",
        C=1.0,
        gamma="scale",
        degree=3,
        split_ratio=0.25,
        random_state=42,
        scale_data=False,
        pca_components=None,
        n_train_samples=12,
        n_test_samples=4,
        plotting_runtime=0.05,
        timestamp="2026-12-24T00-00-00Z",
    )

    assert list(row.keys()) == FIELDNAMES
    assert row["generalization_gap"] == pytest.approx(0.2)
    assert row["degree"] == 0
    assert row["feasibility"] is True
    assert row["num_qubits"] == 0
    assert row["feature_map"] == "N/A"


def test_evaluate_model_zero_division_and_predictions():
    class _ConstantZeroSVC:
        support_ = np.array([0, 1])

        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y_train = np.array([0, 1, 0, 1])
    y_test = np.array([0, 0, 0, 0])

    metrics, preds = evaluate_model(
        _ConstantZeroSVC(),
        X,
        y_train,
        X,
        y_test,
        label="AllZero",
        return_predictions=True,
    )

    assert preds.shape == (4,)
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1_score"] == 0.0
    assert metrics["support_vectors"] == 2
    assert metrics["feasibility"] is True

@pytest.mark.parametrize(
    "mutator",
    [
        lambda c: c.update({"split_ratio": 0.0}),
        lambda c: c.update({"split_ratio": 1.0}),
        lambda c: c.update({"split_ratio": True}),
        lambda c: c.update({"pca_components": []}),
        lambda c: c.__setitem__("svm_params", {**_valid_classical_cfg()["svm_params"], "C": 0}),
        lambda c: c.__setitem__("svm_params", {**_valid_classical_cfg()["svm_params"], "degree": 0}),
        lambda c: c.__setitem__("svm_params", {**_valid_classical_cfg()["svm_params"], "degree": False}),
    ],
)
def test_validate_classical_svm_config_rejects_invalid_values(mutator):
    cfg = _valid_classical_cfg()
    mutator(cfg)
    with pytest.raises(ValueError):
        validate_classical_svm_config(cfg)


def test_validate_classical_svm_config_rejects_missing_keys():
    cfg = _valid_classical_cfg()
    del cfg["svm_params"]["gamma"]
    with pytest.raises(KeyError, match="gamma"):
        validate_classical_svm_config(cfg)


def test_load_config_blocks_path_traversal():
    with pytest.raises(ValueError, match="must resolve inside"):
        load_config("../../etc/passwd")


def test_data_loader_guards_and_split_loading(tmp_path, monkeypatch):
    monkeypatch.setattr("src.utils.data_loader.DATA_DIR", str(tmp_path))

    with pytest.raises(FileNotFoundError):
        dataset_to_filename("missing_dataset")

    with pytest.raises(KeyError, match="target"):
        _split_xy(pd.DataFrame({"x1": [1.0, 2.0]}), "mem")

    with pytest.raises(ValueError, match="empty"):
        _split_xy(
            pd.DataFrame({"x1": pd.Series([], dtype=float), "target": pd.Series([], dtype=int)}),
            "mem",
        )

    (tmp_path / "ds_train.csv").write_text("a,target\n1,0\n2,1\n", encoding="utf-8")
    (tmp_path / "ds_test.csv").write_text("b,target\n3,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Feature column mismatch"):
        load_split_dataset("ds")

    (tmp_path / "ds_test.csv").write_text("a,target\n3,0\n4,1\n", encoding="utf-8")
    X_tr, y_tr, X_te, y_te = load_split_dataset("ds")
    assert len(X_tr) == 2 and len(X_te) == 2

    monkeypatch.setattr(
        "src.utils.data_loader.load_config",
        lambda _name: {"dataset_name": "ds", "train_file": "ds_train.csv", "test_file": "ds_test.csv"},
    )
    data, loaded_cfg = load_dataset_from_config("ignored.yaml")
    assert set(data.keys()) == {"train", "test"}
    assert loaded_cfg["dataset_name"] == "ds"


def test_logger_routing_fieldnames_and_append(tmp_path, monkeypatch):
    monkeypatch.setattr("src.utils.logger._repo_root_from_utils", lambda: str(tmp_path))

    assert _get_dataset_group("parity4d_stressed") == "parity"
    assert _get_dataset_group("breast_cancer_pca2") == "breast_cancer"
    assert _get_dataset_group("ad_hoc_train") == "ad_hoc_data"
    assert _get_dataset_group("wine_top6") == "wine_top6"
    assert _get_dataset_group("custom_set") == "other"

    metrics = {k: 0 for k in FIELDNAMES}
    metrics["dataset"] = "breast_cancer_pca2"
    master_path = Path(log_results(metrics, filename="results/results.csv"))
    log_results(metrics, filename="results/results.csv")
    group_path = tmp_path / "results" / "results_breast_cancer.csv"

    assert master_path.is_file()
    assert group_path.is_file()
    with master_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert list(rows[0].keys()) == FIELDNAMES


@pytest.mark.parametrize("bad_n", [0, -2, True])
def test_evaluate_breast_cancer_rejects_invalid_n_components(monkeypatch, bad_n):
    monkeypatch.setattr(
        "src.phase1.SVM_BreastCancer_PCA.load_config",
        lambda _name: _valid_classical_cfg(),
    )
    with pytest.raises(ValueError, match="n_components"):
        evaluate_breast_cancer_experiment(n_components=bad_n)


def test_evaluate_parity_experiment_uses_custom_output_dir(tmp_path, monkeypatch):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(16, 4))
    y = np.array([0, 1] * 8)
    out_dir = tmp_path / "plots_out"
    logged = []

    monkeypatch.setattr("src.phase1.SVM_Parity.load_config", lambda _name: _valid_classical_cfg())
    monkeypatch.setattr("src.phase1.SVM_Parity.load_dataset_by_key", lambda _key: (X, y))
    monkeypatch.setattr(
        "src.phase1.SVM_Parity.plot_projected_decision_boundary",
        lambda *a, **kw: ("b.png", 0.0),
    )
    monkeypatch.setattr(
        "src.phase1.SVM_Parity.plot_kernel_matrix",
        lambda *a, **kw: "k.png",
    )
    monkeypatch.setattr(
        "src.phase1.SVM_Parity.plot_confusion_matrix",
        lambda *a, **kw: "cm.png",
    )
    monkeypatch.setattr("src.phase1.SVM_Parity.log_results", lambda row: logged.append(row))

    metrics = evaluate_parity_experiment(output_dir=str(out_dir))
    assert out_dir.is_dir()
    assert len(logged) == 1
    assert metrics["dataset"] == "parity4d_stressed"
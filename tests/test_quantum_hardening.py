from types import SimpleNamespace
import numpy as np
import pytest

from src.utils import quantum_pipeline as qp
from src.utils.logger import FIELDNAMES
from src.utils.quantum_evaluator import evaluate_quantum_model
from src.utils.quantum_pipeline import (
    QuantumSVCWrapper,
    build_quantum_2d_boundary_inputs,
    build_quantum_metrics,
    load_quantum_dataset,
    resolve_quantum_run_context,
    resolve_quantum_runtime_config,
)
from src.utils.quantum_visualizer import plot_qsvm_decision_boundary


class _DummyKernel:
    def evaluate(self, x_vec=None, y_vec=None):
        n_x = len(x_vec)
        n_y = len(y_vec) if y_vec is not None else n_x
        return np.zeros((n_x, n_y), dtype=float)


class _SingleClassModel:
    classes_ = np.array([1])

    def fit(self, K, y):
        self.support_ = np.array([0])
        return self

    def decision_function(self, K):
        raise AssertionError("decision_function should not run for single-class models")

    def predict(self, K):
        return np.ones(len(K), dtype=int)


class _BinaryModel:
    classes_ = np.array([0, 1])

    def fit(self, K, y):
        self.support_ = np.array([0, 1])
        return self

    def decision_function(self, K):
        return np.ones(len(K), dtype=float)

    def predict(self, K):
        return np.ones(len(K), dtype=int)


class _FailingPredictWrapper:
    def predict(self, X_grid):
        raise RuntimeError("boom during grid prediction")


class _ConstPredModel:
    def __init__(self, value=1):
        self.value = value

    def fit(self, K, y):
        self.support_ = np.array([0])
        return self

    def predict(self, K):
        return np.full(len(K), self.value, dtype=int)


def test_quantum_svc_wrapper_single_class_skips_decision_function():
    wrapper = QuantumSVCWrapper(_SingleClassModel(), _DummyKernel(), np.zeros((3, 2)))
    preds = wrapper.predict(np.zeros((5, 2)))
    assert preds.shape == (5,)
    assert np.all(preds == 1)


def test_build_quantum_2d_boundary_inputs_strict_4d_returns_none():
    X_4d = np.random.default_rng(0).normal(size=(12, 4))
    X_2d, wrapper, title = build_quantum_2d_boundary_inputs(
        qsvm=_BinaryModel(),
        qkernel=_DummyKernel(),
        X_plot=X_4d,
        base_title="QSVM_Parity",
        random_state=42,
    )
    assert X_2d.shape == (12, 2)
    assert wrapper is None
    assert "QSVM_Parity" in title


def test_resolve_quantum_runtime_config_rejects_non_positive_qubits_and_reps():
    with pytest.raises(ValueError, match="num_qubits"):
        resolve_quantum_runtime_config({"quantum_params": {"num_qubits": 0}})

    with pytest.raises(ValueError, match="reps"):
        resolve_quantum_runtime_config(
            {"quantum_params": {"num_qubits": 4, "reps": 0}}
        )


def test_resolve_quantum_runtime_config_precedence_and_backend_defaults():
    cfg = {
        "num_qubits": 2,
        "quantum_params": {
            "num_qubits": 4,
            "feature_map": "ZZFeatureMap",
            "reps": 1,
            "entanglement": "linear",
            "feature_maps": [
                {"name": "PauliFeatureMap", "reps": 3, "entanglement": "full"}
            ],
        },
    }
    resolved = resolve_quantum_runtime_config(cfg)
    assert resolved["num_qubits"] == 4
    assert resolved["feature_map_name"] == "PauliFeatureMap"
    assert resolved["reps"] == 3
    assert resolved["entanglement"] == "full"
    assert resolved["backend_type"] == "statevector"
    assert resolved["backend_label"] == "CPU_Quantum_Simulator"

    cfg_override = {
        **cfg,
        "backend_config": {"type": "aer_simulator", "backend": "Aer_QASM", "shots": 256},
    }
    resolved_override = resolve_quantum_runtime_config(cfg_override)
    assert resolved_override["backend_type"] == "aer_simulator"
    assert resolved_override["backend_label"] == "Aer_QASM"


def test_resolve_quantum_run_context_baseline_sweep_and_overrides(tmp_path):
    default_baseline = resolve_quantum_run_context(
        runner_name="QSVM_Parity",
        dataset_label="parity4d",
        timestamp="2026-12-23T00-00-00Z",
    )
    assert default_baseline.label_suffix == "_baseline"
    assert (
        f"{qp.os.sep}plots{qp.os.sep}runs{qp.os.sep}quantum{qp.os.sep}QSVM_Parity{qp.os.sep}"
        in default_baseline.output_dir
    )

    baseline = resolve_quantum_run_context(
        runner_name="QSVM_Parity",
        dataset_label="parity4d",
        timestamp="2026-12-23T00-00-00Z",
        output_dir=str(tmp_path / "baseline"),
    )
    assert baseline.label_suffix == "_baseline"
    assert baseline.output_dir.endswith("baseline")

    sweep = resolve_quantum_run_context(
        runner_name="QSVM_Parity",
        dataset_label="parity4d",
        stage_label="stage_01",
        timestamp="2026-12-23T00-00-00Z",
        output_dir=str(tmp_path / "sweep"),
    )
    assert sweep.label_suffix == "_stage_01"
    assert sweep.model_name.endswith("_stage_01")

    default_sweep = resolve_quantum_run_context(
        runner_name="QSVM_Parity",
        dataset_label="parity4d",
        stage_label="stage_02",
        timestamp="2026-12-23T00-00-00Z",
    )
    assert (
        f"{qp.os.sep}plots{qp.os.sep}sweeps{qp.os.sep}quantum{qp.os.sep}QSVM_Parity{qp.os.sep}"
        in default_sweep.output_dir
    )


def test_build_quantum_metrics_normalizes_gamma_and_pca():
    eval_res = {
        "accuracy": 1.0,
        "precision": 1.0,
        "recall": 1.0,
        "f1_score": 1.0,
        "train_accuracy": 1.0,
        "generalization_gap": 0.0,
        "training_runtime": 0.01,
        "prediction_runtime": 0.01,
        "feasibility": True,
        "memory_MB": 1.5,
        "cpu_percent": 0.1,
        "support_vectors": 2,
        "TP": 2,
        "FP": 0,
        "TN": 2,
        "FN": 0,
        "num_qubits": 2,
        "circuit_depth": 3,
    }
    metrics = build_quantum_metrics(
        eval_res,
        model_name="QSVM_Test",
        dataset="parity",
        backend_type="statevector",
        C_val=1.0,
        gamma=None,
        split_ratio=0.8,
        random_state=42,
        scale_data=False,
        pca_components=None,
        n_train_samples=8,
        n_test_samples=2,
        feature_map_name="ZZFeatureMap",
        reps=1,
        entanglement="full",
        plotting_runtime=0.05,
        run_timestamp="2026-12-23T00-00-00Z",
    )
    assert metrics["gamma"] == "N/A"
    assert metrics["pca_components"] == "N/A"


def test_build_quantum_metrics_matches_fieldnames_and_fallback(monkeypatch):
    def _missing(_name):
        raise FileNotFoundError("missing fixture")

    monkeypatch.setattr(qp, "load_dataset_by_key", _missing)
    X_fb, y_fb = load_quantum_dataset(
        "parity4d_stressed", num_bits=4, allow_parity_fallback=True
    )
    assert X_fb.shape == (32, 4)
    assert y_fb.shape == (32,)

    with pytest.raises(FileNotFoundError):
        load_quantum_dataset("parity4d_stressed", allow_parity_fallback=False)

    eval_res = {
        "accuracy": 0.5,
        "precision": 0.0,
        "recall": 0.0,
        "f1_score": 0.0,
        "train_accuracy": 0.5,
        "generalization_gap": 0.0,
        "training_runtime": 0.01,
        "prediction_runtime": 0.01,
        "feasibility": True,
        "memory_MB": 1.0,
        "cpu_percent": 0.1,
        "support_vectors": 1,
        "TP": 0,
        "FP": 1,
        "TN": 1,
        "FN": 0,
        "num_qubits": 4,
        "circuit_depth": 2,
    }
    metrics = build_quantum_metrics(
        eval_res,
        model_name="QSVM_Parity",
        dataset="parity4d_stressed",
        backend_type="statevector",
        C_val=1.0,
        gamma=None,
        split_ratio=0.8,
        random_state=42,
        scale_data=False,
        pca_components=None,
        n_train_samples=4,
        n_test_samples=2,
        feature_map_name="ZZFeatureMap",
        reps=1,
        entanglement="full",
        plotting_runtime=0.02,
        run_timestamp="2026-12-23T00-00-00Z",
    )
    assert set(metrics.keys()) == set(FIELDNAMES)


def test_plot_qsvm_decision_boundary_scatter_only_and_fallback_flag(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("matplotlib.pyplot.show", lambda: None)
    X = np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 1.0], [1.0, 0.0]])
    y = np.array([0, 1, 1, 0])

    out_scatter = plot_qsvm_decision_boundary(
        model=None,
        X=X,
        y=y,
        title="Parity Scatter",
        save=True,
        show=False,
        output_dir=str(tmp_path),
        grid_steps=10,
    )
    assert out_scatter

    with pytest.raises(RuntimeError, match="boom during grid prediction"):
        plot_qsvm_decision_boundary(
            model=_FailingPredictWrapper(),
            X=X,
            y=y,
            title="Should Fail",
            save=False,
            show=False,
            grid_steps=10,
            allow_fallback=False,
        )

    out_fallback = plot_qsvm_decision_boundary(
        model=_FailingPredictWrapper(),
        X=X,
        y=y,
        title="Fallback OK",
        save=True,
        show=False,
        output_dir=str(tmp_path),
        grid_steps=10,
        allow_fallback=True,
    )
    assert out_fallback


def test_evaluate_quantum_model_guards_feature_map_metadata():
    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [1.5, 1.5]])
    y = np.array([0, 1, 0, 1])
    broken_fm = SimpleNamespace(
        num_qubits="bad",
        decompose=lambda: SimpleNamespace(
            depth=lambda: (_ for _ in ()).throw(RuntimeError("no depth"))
        ),
    )

    res = evaluate_quantum_model(
        qsvm=_BinaryModel(),
        qkernel=_DummyKernel(),
        X_train=X,
        y_train=y,
        X_test=X[:2],
        y_test=y[:2],
        feature_map=broken_fm,
    )
    assert res["num_qubits"] == 0
    assert res["circuit_depth"] == 0


def test_evaluate_quantum_model_single_class_predictions_zero_division():
    X = np.array([[0.0, 1.0], [1.0, 0.0], [0.5, 0.5], [1.5, 1.5]])
    y = np.array([0, 1, 0, 1])

    class _ZeroKernel:
        def evaluate(self, x_vec=None, y_vec=None):
            n_x = len(x_vec)
            n_y = len(y_vec) if y_vec is not None else n_x
            return np.zeros((n_x, n_y), dtype=float)

    res = evaluate_quantum_model(
        qsvm=_ConstPredModel(value=0),
        qkernel=_ZeroKernel(),
        X_train=X,
        y_train=y,
        X_test=X[:2],
        y_test=y[:2],
        feature_map=None,
    )
    assert res["precision"] == 0.0
    assert res["recall"] == 0.0
    assert res["f1_score"] == 0.0
    assert (res["TN"], res["FP"], res["FN"], res["TP"]) == (1, 0, 1, 0)
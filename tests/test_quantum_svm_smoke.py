from pathlib import Path
import numpy as np
import pytest

from src.utils import quantum_pipeline as qp
from src.utils.logger import FIELDNAMES, log_results
from src.utils.quantum_evaluator import evaluate_quantum_model
from src.utils.quantum_pipeline import (
    QuantumSVCWrapper,
    build_feature_map,
    build_quantum_metrics,
    load_quantum_dataset,
    resolve_quantum_run_context,
    resolve_quantum_runtime_config,
)


class _DummyPrecomputedSVC:
    classes_ = np.array([0, 1])

    def fit(self, K, y):
        self.support_ = np.array([0, 1])
        return self

    def decision_function(self, K):
        return np.linspace(-1.0, 1.0, len(K))

    def predict(self, K):
        return np.array([i % 2 for i in range(len(K))], dtype=int)


class _FakeQuantumKernel:
    def evaluate(self, x_vec=None, y_vec=None):
        n_x = len(x_vec)
        n_y = len(y_vec) if y_vec is not None else n_x
        return np.eye(n_x, n_y, dtype=float)


def test_quantum_parity_fallback_and_feature_map_smoke(monkeypatch):
    def _missing(_name):
        raise FileNotFoundError("missing fixture")

    monkeypatch.setattr(qp, "load_dataset_by_key", _missing)

    cfg = {
        "dataset_name": "parity4d_stressed",
        "split_ratio": 0.25,
        "random_state": 42,
        "scale_data": False,
        "quantum_params": {
            "num_qubits": 4,
            "feature_map": "ZZFeatureMap",
            "reps": 1,
            "entanglement": "full",
        },
    }
    runtime_cfg = resolve_quantum_runtime_config(cfg, default_qubits=4)
    feature_map = build_feature_map(
        runtime_cfg["feature_map_config"], runtime_cfg["num_qubits"]
    )

    X, y = load_quantum_dataset(
        cfg["dataset_name"],
        num_bits=runtime_cfg["num_qubits"],
        allow_parity_fallback=True,
    )
    assert X.shape == (32, 4)
    assert y.shape == (32,)
    assert feature_map.num_qubits == 4


def test_quantum_evaluate_metrics_and_logger_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr("src.utils.logger._repo_root_from_utils", lambda: str(tmp_path))

    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(8, 2))
    y_train = np.array([0, 1] * 4)
    X_test = rng.normal(size=(4, 2))
    y_test = np.array([0, 1, 0, 1])

    qkernel = _FakeQuantumKernel()
    qsvm = _DummyPrecomputedSVC()

    eval_res = evaluate_quantum_model(
        qsvm=qsvm,
        qkernel=qkernel,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        label="QSVM_Parity_smoke",
        feature_map=None,
        backend_name="statevector",
    )

    run_ctx = resolve_quantum_run_context(
        runner_name="QSVM_Parity",
        dataset_label="parity4d_stressed",
        timestamp="2026-12-26T00-00-00Z",
        output_dir=str(tmp_path / "plots"),
    )

    metrics = build_quantum_metrics(
        eval_res,
        model_name=run_ctx.model_name,
        dataset="parity4d_stressed",
        backend_type="statevector",
        C_val=1.0,
        gamma=None,
        split_ratio=0.25,
        random_state=42,
        scale_data=False,
        pca_components=None,
        n_train_samples=len(X_train),
        n_test_samples=len(X_test),
        feature_map_name="ZZFeatureMap",
        reps=1,
        entanglement="full",
        plotting_runtime=0.0,
        run_timestamp=run_ctx.run_timestamp,
    )

    assert list(metrics.keys()) == FIELDNAMES

    master_csv = Path(log_results(metrics, filename="results/results.csv"))
    group_csv = tmp_path / "results" / "results_parity.csv"
    assert master_csv.is_file()
    assert group_csv.is_file()

    wrapper = QuantumSVCWrapper(qsvm, qkernel, X_train)
    grid_preds = wrapper.predict(np.zeros((3, 2)))
    assert grid_preds.shape == (3,)
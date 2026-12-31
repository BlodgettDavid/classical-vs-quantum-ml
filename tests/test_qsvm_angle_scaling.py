# tests/test_qsvm_angle_scaling.py
import numpy as np
import pytest

from src.phase3 import QSVM_BreastCancer_PCA as q_bc


class _RecordingKernel:
    def __init__(self):
        self.calls = []

    def evaluate(self, x_vec=None, y_vec=None):
        x_arr = np.asarray(x_vec, dtype=float)
        y_arr = np.asarray(y_vec, dtype=float) if y_vec is not None else x_arr
        self.calls.append((x_arr.copy(), y_arr.copy()))
        # Simple deterministic linear-like Gram matrix (positive semi-definite enough for SVC)
        return x_arr @ y_arr.T


def _make_fake_dataset():
    rng = np.random.default_rng(7)
    X_0 = rng.normal(loc=-2.0, scale=0.6, size=(20, 4))
    X_1 = rng.normal(loc=2.0, scale=0.6, size=(20, 4))
    X = np.vstack([X_0, X_1])
    y = np.array([0] * 20 + [1] * 20)
    return X, y


def _patch_fast_runtime(monkeypatch, tmp_path):
    """Mock config, dataset, kernel, plotting, and CSV logging for sub-second tests."""
    captured = {"kernel": _RecordingKernel(), "eval_inputs": {}, "boundary_args": {}, "logged": []}

    fake_cfg = {
        "dataset_name": "breast_cancer",
        "split_ratio": 0.25,
        "random_state": 42,
        "scale_data": True,
        "pca_components": [2],
        "svm_params": {"C": 1.0, "degree": 0},
        "quantum_params": {"feature_map": "PauliFeatureMap", "reps": 1, "entanglement": "linear"},
        "visualization": {"grid_steps": 10},
    }

    monkeypatch.setattr(q_bc, "load_quantum_config", lambda *args, **kwargs: fake_cfg)
    monkeypatch.setattr(q_bc, "load_quantum_dataset", lambda *args, **kwargs: _make_fake_dataset())
    monkeypatch.setattr(
        q_bc,
        "resolve_quantum_runtime_config",
        lambda cfg, default_qubits=2: {
            "feature_map_config": {},
            "backend_config": {},
            "backend_type": "statevector",
            "feature_map_name": "PauliFeatureMap",
            "reps": 1,
            "entanglement": "linear",
        },
    )
    monkeypatch.setattr(q_bc, "build_feature_map", lambda *args, **kwargs: object())
    monkeypatch.setattr(q_bc, "get_quantum_kernel", lambda *args, **kwargs: captured["kernel"])

    orig_eval = q_bc.evaluate_quantum_model

    def spy_eval(*args, **kwargs):
        captured["eval_inputs"] = {
            "X_train": kwargs["X_train"].copy(),
            "X_test": kwargs["X_test"].copy(),
        }
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(q_bc, "evaluate_quantum_model", spy_eval)
    monkeypatch.setattr(q_bc, "plot_quantum_kernel_matrix", lambda *args, **kwargs: None)
    monkeypatch.setattr(q_bc, "plot_quantum_confusion_matrix", lambda *args, **kwargs: None)

    def spy_plot_boundary(*, model, X, y, **kwargs):
        captured["boundary_args"] = {"model": model, "X": X.copy(), "y": y.copy()}

    monkeypatch.setattr(q_bc, "plot_qsvm_decision_boundary", spy_plot_boundary)
    monkeypatch.setattr(q_bc, "log_results", lambda metrics: captured["logged"].append(metrics))
    return captured, str(tmp_path)


def test_angle_scale_none_preserves_unscaled_pca(monkeypatch, tmp_path):
    captured, out_dir = _patch_fast_runtime(monkeypatch, tmp_path)

    q_bc.evaluate_quantum_breast_cancer_experiment(
        n_components=2,
        stage_label="baseline",
        output_dir=out_dir,
        angle_scale=None,
    )

    X_train = captured["eval_inputs"]["X_train"]
    X_2d = captured["boundary_args"]["X"]
    wrapper = captured["boundary_args"]["model"]

    assert np.allclose(X_train, X_2d)
    assert wrapper is not None
    assert wrapper.input_transform is None


def test_angle_scale_minmax_0_pi_bounds_train(monkeypatch, tmp_path):
    captured, out_dir = _patch_fast_runtime(monkeypatch, tmp_path)

    q_bc.evaluate_quantum_breast_cancer_experiment(
        n_components=2,
        stage_label="scale_0_pi",
        output_dir=out_dir,
        angle_scale="minmax_0_pi",
    )

    X_train = captured["eval_inputs"]["X_train"]
    assert np.isclose(X_train.min(), 0.0, atol=1e-6)
    assert np.isclose(X_train.max(), np.pi, atol=1e-6)


def test_angle_scale_minmax_neg_pi_pi_bounds_train(monkeypatch, tmp_path):
    captured, out_dir = _patch_fast_runtime(monkeypatch, tmp_path)

    q_bc.evaluate_quantum_breast_cancer_experiment(
        n_components=2,
        stage_label="scale_neg_pi_pi",
        output_dir=out_dir,
        angle_scale="minmax_neg_pi_pi",
    )

    X_train = captured["eval_inputs"]["X_train"]
    assert np.isclose(X_train.min(), -np.pi, atol=1e-6)
    assert np.isclose(X_train.max(), np.pi, atol=1e-6)


def test_angle_scale_invalid_raises_value_error(monkeypatch, tmp_path):
    _, out_dir = _patch_fast_runtime(monkeypatch, tmp_path)

    with pytest.raises(ValueError, match="Unsupported angle_scale"):
        q_bc.evaluate_quantum_breast_cancer_experiment(
            n_components=2,
            stage_label="bad",
            output_dir=out_dir,
            angle_scale="invalid_mode",
        )


def test_angle_scale_wrapper_avoids_double_scaling(monkeypatch, tmp_path):
    captured, out_dir = _patch_fast_runtime(monkeypatch, tmp_path)

    q_bc.evaluate_quantum_breast_cancer_experiment(
        n_components=2,
        stage_label="wrapper_check",
        output_dir=out_dir,
        angle_scale="minmax_0_pi",
    )

    X_train_scaled = captured["eval_inputs"]["X_train"]
    X_2d_raw_pca = captured["boundary_args"]["X"]
    wrapper = captured["boundary_args"]["model"]

    assert wrapper is not None
    assert wrapper.input_transform is not None
    assert not np.allclose(X_2d_raw_pca, X_train_scaled)

    # Predicting on raw PCA 2D points should feed the exact scaled angles into the kernel once
    kernel = captured["kernel"]
    kernel.calls.clear()
    wrapper.predict(X_2d_raw_pca[:3])
    grid_eval, train_eval = kernel.calls[0]
    assert np.allclose(train_eval, X_train_scaled)
    assert np.allclose(grid_eval, X_train_scaled[:3])
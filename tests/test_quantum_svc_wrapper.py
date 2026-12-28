import numpy as np
import pytest

from src.utils.quantum_pipeline import (
    QuantumSVCWrapper,
    build_quantum_2d_boundary_inputs,
)


class _RecordingKernel:
    def __init__(self):
        self.calls = []

    def evaluate(self, x_vec=None, y_vec=None):
        x_arr = np.asarray(x_vec)
        y_arr = np.asarray(y_vec) if y_vec is not None else x_arr
        self.calls.append((x_arr.copy(), y_arr.copy()))
        return np.zeros((len(x_arr), len(y_arr)), dtype=float)


class _BinaryDecisionModel:
    def __init__(self, classes, scores):
        self.classes_ = np.asarray(classes)
        self._scores = np.asarray(scores, dtype=float)
        self.seen_kernels = []

    def decision_function(self, K):
        self.seen_kernels.append(np.asarray(K).copy())
        return self._scores[: len(K)]


class _SingleClassModel:
    classes_ = np.array([1])

    def decision_function(self, K):
        raise AssertionError("decision_function should not run for single-class models")


class _NoClassesModel:
    def decision_function(self, K):
        return np.array([-0.5, 0.0, 0.8])


def test_quantum_svc_wrapper_binary_thresholding_and_custom_labels():
    kernel = _RecordingKernel()
    model = _BinaryDecisionModel(classes=[-1, 1], scores=[-0.25, 0.0, 0.5])
    X_train = np.array([[0.0, 0.0], [1.0, 1.0]])
    X_grid = np.array([[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]])

    wrapper = QuantumSVCWrapper(model, kernel, X_train)
    scores = wrapper.decision_function(X_grid)
    preds = wrapper.predict(X_grid)

    assert scores.tolist() == [-0.25, 0.0, 0.5]
    assert preds.tolist() == [-1, 1, 1]
    assert len(kernel.calls) == 2
    assert len(model.seen_kernels) == 2


def test_quantum_svc_wrapper_single_class_skips_decision_function():
    kernel = _RecordingKernel()
    X_train = np.array([[0.0, 1.0], [1.0, 0.0]])
    wrapper = QuantumSVCWrapper(_SingleClassModel(), kernel, X_train)

    preds = wrapper.predict(np.zeros((4, 2)))

    assert preds.shape == (4,)
    assert np.all(preds == 1)
    assert kernel.calls == []


def test_quantum_svc_wrapper_applies_input_transform():
    kernel = _RecordingKernel()
    model = _BinaryDecisionModel(classes=[0, 1], scores=[-1.0, 2.0])
    X_train = np.array([[1.0, 2.0], [3.0, 4.0]])
    X_grid = np.array([[5.0, 6.0], [7.0, 8.0]])

    wrapper = QuantumSVCWrapper(
        model,
        kernel,
        X_train,
        input_transform=lambda arr: arr * 10.0,
    )
    preds = wrapper.predict(X_grid)

    assert preds.tolist() == [0, 1]
    grid_eval, train_eval = kernel.calls[0]
    assert np.allclose(grid_eval, X_grid * 10.0)
    assert np.allclose(train_eval, X_train * 10.0)


def test_quantum_svc_wrapper_fallback_without_classes_attribute():
    kernel = _RecordingKernel()
    X_train = np.array([[0.0, 0.0], [1.0, 1.0]])
    wrapper = QuantumSVCWrapper(_NoClassesModel(), kernel, X_train)

    preds = wrapper.predict(np.zeros((3, 2)))

    assert preds.dtype == int
    assert preds.tolist() == [0, 1, 1]


@pytest.mark.parametrize(
    ("shape", "pre_pca", "expected_wrapper", "expected_tag"),
    [
        ((10, 2), None, True, "[native 2D]"),
        ((10, 2), 2, True, "[PCA=2 space]"),
        ((10, 4), None, False, "trained 4D -> PCA(2) plot"),
        ((10, 4), 4, False, "trained PCA=4 -> PCA(2) plot"),
    ],
)
def test_build_quantum_2d_boundary_inputs_provenance_tags(
    shape, pre_pca, expected_wrapper, expected_tag
):
    rng = np.random.default_rng(42)
    X_plot = rng.normal(size=shape)
    kernel = _RecordingKernel()
    model = _BinaryDecisionModel(classes=[0, 1], scores=np.zeros(shape[0]))

    X_2d, wrapper, title = build_quantum_2d_boundary_inputs(
        qsvm=model,
        qkernel=kernel,
        X_plot=X_plot,
        base_title="QSVM Boundary",
        random_state=42,
        pre_pca_components=pre_pca,
    )

    assert X_2d.shape == (shape[0], 2)
    assert (wrapper is not None) is expected_wrapper
    assert expected_tag in title
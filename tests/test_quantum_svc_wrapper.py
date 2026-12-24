import numpy as np
from sklearn.svm import SVC

from src.utils.quantum_pipeline import QuantumSVCWrapper


class _RBFishFakeKernel:
    def evaluate(self, x_vec, y_vec=None):
        x = np.asarray(x_vec, dtype=float)
        y = x if y_vec is None else np.asarray(y_vec, dtype=float)
        diff = x[:, None, :] - y[None, :, :]
        return np.exp(-0.5 * np.sum(diff ** 2, axis=2))


class _SingleClassDummySVC:
    classes_ = np.array([1])

    def decision_function(self, K):
        return np.zeros(len(K), dtype=float)


def test_quantum_svc_wrapper_binary_grid_predictions():
    X_train = np.array(
        [
            [-1.0, -1.0],
            [-0.8, -1.2],
            [1.0, 1.0],
            [1.2, 0.8],
        ]
    )
    y_train = np.array([0, 0, 1, 1])

    kernel = _RBFishFakeKernel()
    svc = SVC(kernel="precomputed", C=1.0).fit(kernel.evaluate(X_train), y_train)
    wrapper = QuantumSVCWrapper(svc, kernel, X_train)

    X_grid = np.array([[-0.9, -1.0], [1.1, 0.9]])
    scores = wrapper.decision_function(X_grid)
    preds = wrapper.predict(X_grid)

    assert scores.shape == (2,)
    assert preds.shape == (2,)
    assert set(np.unique(preds)).issubset({0, 1})
    assert preds[0] == 0
    assert preds[1] == 1

def test_quantum_svc_wrapper_single_class_fallback():
    X_train = np.array([[0.0, 0.0], [0.1, 0.1], [0.2, 0.2]])
    kernel = _RBFishFakeKernel()
    wrapper = QuantumSVCWrapper(_SingleClassDummySVC(), kernel, X_train)

    X_grid = np.array([[0.0, 0.0], [1.0, 1.0]])
    preds = wrapper.predict(X_grid)

    assert preds.shape == (2,)
    assert np.all(preds == 1)
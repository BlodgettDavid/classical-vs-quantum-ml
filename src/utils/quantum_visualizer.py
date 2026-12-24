# src/utils/quantum_visualizer.py
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for batch execution
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


def _repo_root_from_utils() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def _sanitize_filename(title: str) -> str:
    return (
        title.lower()
        .replace("(", "")
        .replace(")", "")
        .replace(":", "")
        .replace("/", "_")
        .replace(" ", "_")
        + ".png"
    )


def _save_figure(fig: plt.Figure, title: str, filename: str | None, output_dir: str | None) -> str:
    root = _repo_root_from_utils()
    target_dir = output_dir if output_dir else os.path.join(root, "plots", "sweeps")
    os.makedirs(target_dir, exist_ok=True)
    fname = filename if filename else _sanitize_filename(title)
    saved_path = os.path.join(target_dir, fname)
    fig.savefig(saved_path, dpi=120, bbox_inches="tight", pad_inches=0.18)
    print(f"[quantum_visualizer] saved plot to: {saved_path}")
    return saved_path


def plot_quantum_kernel_matrix(
    kernel_matrix: np.ndarray,
    title: str = "Quantum Kernel Matrix",
    save: bool = True,
    show: bool = True,
    filename: str | None = None,
    output_dir: str | None = None,
) -> str:
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    cax = ax.imshow(kernel_matrix, interpolation="nearest", cmap="viridis")
    fig.colorbar(cax, ax=ax)
    ax.set_title(title, fontsize=11, pad=10)
    fig.tight_layout()

    saved_path = ""
    if save:
        saved_path = _save_figure(fig, title, filename, output_dir)

    if show:
        plt.show()

    plt.close(fig)
    return saved_path


def plot_quantum_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Quantum Confusion Matrix",
    save: bool = True,
    show: bool = True,
    filename: str | None = None,
    output_dir: str | None = None,
) -> str:
    """Renders a 2x2 categorical confusion matrix heatmap with cell count annotations."""
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(6.2, 4.8))
    cax = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(cax, ax=ax)

    total = np.sum(cm)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            count = cm[i, j]
            pct = (count / total * 100) if total > 0 else 0
            ax.text(
                j,
                i,
                f"{count}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color="white" if cm[i, j] > (cm.max() / 2.0) else "black",
                fontsize=11,
                fontweight="bold",
            )

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Class 0", "Class 1"])
    ax.set_yticklabels(["Class 0", "Class 1"])
    ax.set_xlabel("Predicted Label", fontweight="bold")
    ax.set_ylabel("True Label", fontweight="bold")
    ax.set_title(title, fontsize=10.5, pad=12)
    fig.tight_layout()

    saved_path = ""
    if save:
        saved_path = _save_figure(fig, title, filename, output_dir)

    if show:
        plt.show()

    plt.close(fig)
    return saved_path


def format_db_title(
    base_title: str,
    *,
    trained_dims: int,
    plot_dims: int = 2,
    pre_pca_components: int | None = None,
) -> str:
    """Append provenance tag strictly to decision-boundary plot titles."""
    if pre_pca_components is not None and pre_pca_components == plot_dims:
        tag = f"PCA={plot_dims} space"
    elif trained_dims == plot_dims and pre_pca_components is None:
        tag = "native 2D"
    else:
        source_label = (
            f"PCA={pre_pca_components}"
            if pre_pca_components is not None
            else f"{trained_dims}D"
        )
        tag = f"trained {source_label} -> PCA({plot_dims}) plot"
    return f"{base_title} [{tag}]"


def plot_qsvm_decision_boundary(
    model=None,
    X: np.ndarray = None,
    y: np.ndarray = None,
    title: str = "Quantum SVM Decision Boundary",
    save: bool = True,
    show: bool = True,
    filename: str | None = None,
    output_dir: str | None = None,
    qsvc=None,
    do_pca: bool = False,
    grid_steps: int = 50,
    allow_fallback: bool = False,
    **kwargs,
) -> str:
    """Renders the decision boundary for a quantum model/classifier on 2D feature data."""
    classifier = model if model is not None else qsvc

    fig, ax = plt.subplots(figsize=(8.2, 6.2))

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.linspace(x_min, x_max, grid_steps),
        np.linspace(y_min, y_max, grid_steps),
    )

    plot_title = title
    if classifier is None:
        plot_title = f"{title} [scatter only]"
    else:
        try:
            Z = classifier.predict(np.c_[xx.ravel(), yy.ravel()])
        except Exception as exc:
            if not allow_fallback:
                raise
            print(
                f"[quantum_visualizer] WARNING: boundary prediction failed ({exc}); "
                "falling back to zeros."
            )
            Z = np.zeros(xx.ravel().shape)
        Z = np.asarray(Z).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.coolwarm)

    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors="k", cmap=plt.cm.coolwarm, s=40)
    ax.set_title(plot_title, fontsize=10.5, pad=12)
    ax.set_xlabel("PCA Feature 1", fontweight="bold")
    ax.set_ylabel("PCA Feature 2", fontweight="bold")
    fig.tight_layout()

    saved_path = ""
    if save:
        saved_path = _save_figure(fig, plot_title, filename, output_dir)

    if show:
        plt.show()

    plt.close(fig)
    return saved_path
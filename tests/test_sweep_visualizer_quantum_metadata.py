import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import sweep_visualizer
from src.utils.sweep_visualizer import generate_sweep_summaries


def _write_sweep_csv(tmp_path, rows, extra_cols=None, name="sweep.csv"):
    base_rows = []
    for idx, (train_acc, test_acc, gap, c_val) in enumerate(rows, start=1):
        row = {
            "model": f"Stage{idx}",
            "C": c_val,
            "train_accuracy": train_acc,
            "accuracy": test_acc,
            "generalization_gap": gap,
            "timestamp": "20270101_000000",
        }
        if extra_cols:
            for col, values in extra_cols.items():
                row[col] = values[idx - 1]
        base_rows.append(row)
    csv_path = tmp_path / name
    pd.DataFrame(base_rows).to_csv(csv_path, index=False)
    return str(csv_path)


def test_populated_quantum_metadata_renders_footer(tmp_path, monkeypatch):
    captured_texts = []
    orig_subplots = plt.subplots

    def spy_subplots(*args, **kwargs):
        fig, ax = orig_subplots(*args, **kwargs)
        orig_text = fig.text

        def spy_text(*t_args, **t_kwargs):
            if t_args and len(t_args) >= 3:
                captured_texts.append(t_args[2])
            return orig_text(*t_args, **t_kwargs)

        fig.text = spy_text
        return fig, ax

    monkeypatch.setattr(sweep_visualizer.plt, "subplots", spy_subplots)

    csv_path = _write_sweep_csv(
        tmp_path,
        rows=[(0.8, 0.75, 0.05, 1.0), (0.9, 0.85, 0.05, 10.0)],
        extra_cols={
            "feature_map": ["ZZFeatureMap", "ZZFeatureMap"],
            "reps": [2, 2],
            "entanglement": ["linear", "linear"],
        },
    )
    out_dir = tmp_path / "out"
    sweep_visualizer.generate_sweep_summaries(csv_path, str(out_dir), "QSVM_Test")

    assert (out_dir / "sweep_trend_QSVM_Test.png").exists()
    assert any(
        "feature_map: ZZFeatureMap" in t and "reps: 2" in t and "entanglement: linear" in t
        for t in captured_texts
    )


def test_mixed_reps_float_and_nan_normalizes_to_int_and_na(tmp_path, monkeypatch):
    captured_texts = []
    orig_subplots = plt.subplots

    def spy_subplots(*args, **kwargs):
        fig, ax = orig_subplots(*args, **kwargs)
        orig_text = fig.text

        def spy_text(*t_args, **t_kwargs):
            if t_args and len(t_args) >= 3:
                captured_texts.append(t_args[2])
            return orig_text(*t_args, **t_kwargs)

        fig.text = spy_text
        return fig, ax

    monkeypatch.setattr(sweep_visualizer.plt, "subplots", spy_subplots)

    csv_path = _write_sweep_csv(
        tmp_path,
        rows=[(0.7, 0.65, 0.05, 0.1), (0.8, 0.75, 0.05, 1.0), (0.85, 0.8, 0.05, 10.0)],
        extra_cols={
            "feature_map": ["PauliFeatureMap", "PauliFeatureMap", "PauliFeatureMap"],
            "reps": [2.0, np.nan, 3.0],
            "entanglement": ["full", "   ", None],
        },
    )
    out_dir = tmp_path / "out_mixed"
    sweep_visualizer.generate_sweep_summaries(csv_path, str(out_dir), "QSVM_Mixed")

    footer = next((t for t in captured_texts if t.startswith("Quantum Metadata:")), "")
    assert "reps: 2, n/a, 3" in footer
    assert "2.0" not in footer
    assert "entanglement: full, n/a" in footer


def test_all_na_metadata_omits_footer(tmp_path, monkeypatch):
    captured_texts = []
    orig_subplots = plt.subplots

    def spy_subplots(*args, **kwargs):
        fig, ax = orig_subplots(*args, **kwargs)
        orig_text = fig.text

        def spy_text(*t_args, **t_kwargs):
            if t_args and len(t_args) >= 3:
                captured_texts.append(t_args[2])
            return orig_text(*t_args, **t_kwargs)

        fig.text = spy_text
        return fig, ax

    monkeypatch.setattr(sweep_visualizer.plt, "subplots", spy_subplots)

    csv_path = _write_sweep_csv(
        tmp_path,
        rows=[(0.7, 0.65, 0.05, 1.0)],
        extra_cols={
            "feature_map": [np.nan],
            "reps": [np.nan],
            "entanglement": [""],
        },
    )
    out_dir = tmp_path / "out_na"
    sweep_visualizer.generate_sweep_summaries(csv_path, str(out_dir), "QSVM_NA")

    assert (out_dir / "sweep_trend_QSVM_NA.png").exists()
    assert not any(t.startswith("Quantum Metadata:") for t in captured_texts)


def test_legacy_csv_without_metadata_columns_preserved(tmp_path, monkeypatch):
    captured_texts = []
    orig_subplots = plt.subplots

    def spy_subplots(*args, **kwargs):
        fig, ax = orig_subplots(*args, **kwargs)
        orig_text = fig.text

        def spy_text(*t_args, **t_kwargs):
            if t_args and len(t_args) >= 3:
                captured_texts.append(t_args[2])
            return orig_text(*t_args, **t_kwargs)

        fig.text = spy_text
        return fig, ax

    monkeypatch.setattr(sweep_visualizer.plt, "subplots", spy_subplots)

    csv_path = _write_sweep_csv(tmp_path, rows=[(0.88, 0.84, 0.04, 1.0)])
    out_dir = tmp_path / "out_legacy"
    sweep_visualizer.generate_sweep_summaries(csv_path, str(out_dir), "SVM_Legacy")

    assert (out_dir / "sweep_trend_SVM_Legacy.png").exists()
    assert not any(t.startswith("Quantum Metadata:") for t in captured_texts)


def test_generate_sweep_summaries_uses_sidecar_metadata_fallback(tmp_path, monkeypatch):
    sweep_csv = tmp_path / "results_quantum_parity_sweeps.csv"
    sidecar_csv = tmp_path / "results_parity.csv"
    out_dir = tmp_path / "plots"

    pd.DataFrame([
        {
            "timestamp": "2027-01-01T23-21-37Z",
            "model": "QSVM_Parity_Stage1",
            "stage": "Stage1",
            "C": 0.1,
            "gamma": 0.01,
            "train_accuracy": 1.0,
            "accuracy": 0.5,
            "generalization_gap": 0.5,
        }
    ]).to_csv(sweep_csv, index=False)

    pd.DataFrame([
        {
            "timestamp": "2027-01-01T20-00-00Z",
            "model": "QSVM_Parity_Stage1",
            "feature_map": "PauliFeatureMap",
            "reps": 1,
            "entanglement": "linear",
        },
        {
            "timestamp": "2027-01-01T23-21-40Z",
            "model": "QSVM_Parity_Stage1",
            "feature_map": "ZZFeatureMap",
            "reps": 2,
            "entanglement": "full",
        },
    ]).to_csv(sidecar_csv, index=False)

    captured = {}
    orig_text = sweep_visualizer.plt.Figure.text

    def spy_text(self, x, y, s, *args, **kwargs):
        if isinstance(s, str) and s.startswith("Quantum Metadata:"):
            captured["footer"] = s
        return orig_text(self, x, y, s, *args, **kwargs)

    monkeypatch.setattr(sweep_visualizer.plt.Figure, "text", spy_text)

    generate_sweep_summaries(
        str(sweep_csv),
        str(out_dir),
        "QSVM_Parity",
        timestamp_filter="2027-01-01T23-21-37Z",
        metadata_csv_path=str(sidecar_csv),
    )

    assert (out_dir / "sweep_trend_QSVM_Parity_2027-01-01T23-21-37Z.png").exists()
    assert captured.get("footer") == (
        "Quantum Metadata: feature_map: ZZFeatureMap | reps: 2 | entanglement: full"
    )
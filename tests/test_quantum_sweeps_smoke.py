import os
import pandas as pd

from src.experiments import run_quantum_breast_cancer_pca_sweep as q_bc_sweep
from src.experiments import run_quantum_parity_sweep as q_parity_sweep
from src.utils.sweep_visualizer import generate_sweep_summaries


def test_quantum_parity_sweep_smoke(monkeypatch, tmp_path):
    captured_calls = []

    def fake_eval(*, C_val, gamma_val, stage_label, timestamp, output_dir=None, **kwargs):
        captured_calls.append(
            {
                "C_val": C_val,
                "gamma_val": gamma_val,
                "stage_label": stage_label,
                "timestamp": timestamp,
                "output_dir": output_dir,
            }
        )
        return {
            "model": f"QSVM_Parity_parity4d_stressed_{stage_label}",
            "train_accuracy": 0.9,
            "accuracy": 0.75,
            "generalization_gap": 0.15,
        }

    def fake_summaries(*, csv_path, output_dir, family_name, timestamp_filter=None):
        os.makedirs(output_dir, exist_ok=True)
        out_file = os.path.join(output_dir, f"sweep_trend_{family_name}_{timestamp_filter}.png")
        with open(out_file, "wb") as f:
            f.write(b"PNG")

    monkeypatch.setattr(q_parity_sweep, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(q_parity_sweep, "evaluate_quantum_parity_experiment", fake_eval)
    monkeypatch.setattr("src.utils.quantum_sweep.generate_sweep_summaries", fake_summaries)

    ts = q_parity_sweep.run_quantum_sweep()

    assert len(captured_calls) == 5
    assert captured_calls[0]["stage_label"] == "Stage1"
    assert all(
        call["output_dir"].endswith(os.path.join("plots", "sweeps", "quantum", "QSVM_Parity", ts))
        for call in captured_calls
    )

    master_csv = tmp_path / "results" / "results_quantum_sweeps.csv"
    parity_csv = tmp_path / "results" / "results_quantum_parity_sweeps.csv"
    assert master_csv.exists()
    assert parity_csv.exists()

    df = pd.read_csv(parity_csv)
    assert list(df["stage"]) == ["Stage1", "Stage2", "Stage3", "Stage4", "Stage5"]
    assert all(m.count("QSVM_Parity_") == 1 for m in df["model"])


def test_quantum_breast_cancer_sweep_smoke(monkeypatch, tmp_path):
    captured_calls = []

    def fake_eval(*, n_components, C_val, gamma_val, stage_label, timestamp, output_dir=None, **kwargs):
        captured_calls.append(
            {
                "n_components": n_components,
                "C_val": C_val,
                "gamma_val": gamma_val,
                "stage_label": stage_label,
                "timestamp": timestamp,
                "output_dir": output_dir,
            }
        )
        return {
            "model": f"QSVM_BreastCancer_PCA_breast_cancer_pca{n_components}_{stage_label}",
            "train_accuracy": 0.95,
            "accuracy": 0.92,
            "generalization_gap": 0.03,
        }

    def fake_summaries(*, csv_path, output_dir, family_name, timestamp_filter=None):
        os.makedirs(output_dir, exist_ok=True)
        out_file = os.path.join(output_dir, f"sweep_trend_{family_name}_{timestamp_filter}.png")
        with open(out_file, "wb") as f:
            f.write(b"PNG")

    monkeypatch.setattr(q_bc_sweep, "ROOT_DIR", str(tmp_path))
    monkeypatch.setattr(q_bc_sweep, "load_config", lambda *args, **kwargs: {"dataset_name": "breast_cancer"})
    monkeypatch.setattr(q_bc_sweep, "evaluate_quantum_breast_cancer_experiment", fake_eval)
    monkeypatch.setattr("src.utils.quantum_sweep.generate_sweep_summaries", fake_summaries)

    ts = q_bc_sweep.run_quantum_breast_cancer_sweep()

    assert len(captured_calls) == 5
    assert [c["n_components"] for c in captured_calls] == [2, 2, 4, 4, 8]
    assert all(c["gamma_val"] == "N/A" for c in captured_calls)
    assert all(
        c["output_dir"].endswith(
            os.path.join("plots", "sweeps", "quantum", "QSVM_BreastCancer_PCA", ts)
        )
        for c in captured_calls
    )

    bc_csv = tmp_path / "results" / "results_quantum_breast_cancer_sweeps.csv"
    assert bc_csv.exists()
    df = pd.read_csv(bc_csv)
    assert len(df) == 5


def test_sweep_visualizer_headless_quantum_csv(tmp_path):
    csv_path = tmp_path / "results_quantum_parity_sweeps.csv"
    out_dir = tmp_path / "plots"
    df = pd.DataFrame(
        [
            {
                "timestamp": "2026-12-26T00-00-00Z",
                "model": "QSVM_Parity_parity4d_stressed_Stage1",
                "stage": "Stage1",
                "C": 0.1,
                "gamma": 0.01,
                "train_accuracy": 0.8,
                "accuracy": 0.6,
                "generalization_gap": 0.2,
            },
            {
                "timestamp": "2026-12-26T00-00-00Z",
                "model": "QSVM_Parity_parity4d_stressed_Stage2",
                "stage": "Stage2",
                "C": 1.0,
                "gamma": 0.1,
                "train_accuracy": 0.9,
                "accuracy": 0.7,
                "generalization_gap": 0.2,
            },
        ]
    )
    df.to_csv(csv_path, index=False)

    generate_sweep_summaries(
        csv_path=str(csv_path),
        output_dir=str(out_dir),
        family_name="QSVM_Parity",
        timestamp_filter="2026-12-26T00-00-00Z",
    )

    expected = out_dir / "sweep_trend_QSVM_Parity_2026-12-26T00-00-00Z.png"
    assert expected.exists()
    assert expected.stat().st_size > 0
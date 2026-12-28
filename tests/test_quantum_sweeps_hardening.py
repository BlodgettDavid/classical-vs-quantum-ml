import re
import pandas as pd

from src.utils.quantum_sweep import (
    append_sweep_csvs,
    build_sweep_summary_row,
    create_sweep_timestamp,
    execute_quantum_sweep,
)


def test_create_sweep_timestamp_utc_format():
    ts = create_sweep_timestamp()
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z", ts)


def test_build_sweep_summary_row_normalizes_gamma_and_pca():
    row = build_sweep_summary_row(
        timestamp="2026-12-26T12-00-00Z",
        stage_name="Stage1",
        C_val=0.1,
        gamma_val=None,
        metrics={"train_accuracy": 0.85, "accuracy": 0.80, "generalization_gap": 0.05},
        fallback_model="QSVM_BreastCancer_PCA_Stage1",
        pca_components=2,
    )
    assert row["model"] == "QSVM_BreastCancer_PCA_Stage1"
    assert row["gamma"] == "N/A"
    assert row["pca"] == 2


def test_append_sweep_csvs_deduplicates_and_creates_parents(tmp_path):
    csv_a = tmp_path / "nested" / "master.csv"
    csv_b = tmp_path / "dataset.csv"
    rows = [
        {
            "timestamp": "2026-12-26T12-00-00Z",
            "model": "QSVM_Parity_parity4d_stressed_Stage1",
            "stage": "Stage1",
            "C": 0.1,
            "gamma": 0.01,
            "train_accuracy": 0.9,
            "accuracy": 0.75,
            "generalization_gap": 0.15,
        }
    ]

    append_sweep_csvs(rows, [str(csv_a), str(csv_b)])
    append_sweep_csvs(rows, [str(csv_a), str(csv_b)])

    assert len(pd.read_csv(csv_a)) == 1
    assert len(pd.read_csv(csv_b)) == 1


def test_execute_quantum_sweep_fallback_model_and_output_dir(monkeypatch, tmp_path):
    seen_dirs = []

    def run_stage(step, timestamp, output_dir):
        seen_dirs.append(output_dir)
        return {"train_accuracy": 1.0, "accuracy": 0.5, "generalization_gap": 0.5}, None

    monkeypatch.setattr(
        "src.utils.quantum_sweep.generate_sweep_summaries",
        lambda **kwargs: None,
    )

    ts = execute_quantum_sweep(
        root_dir=str(tmp_path),
        family_name="QSVM_Parity",
        banner_title="TEST BANNER",
        completion_message="TEST DONE",
        stages=[{"stage": "Stage1", "C": 0.1, "gamma": 0.01, "desc": "Base"}],
        dataset_csv_name="results_quantum_parity_sweeps.csv",
        run_stage=run_stage,
    )

    assert seen_dirs == [str(tmp_path / "plots" / "sweeps" / "quantum" / "QSVM_Parity" / ts)]
    df = pd.read_csv(tmp_path / "results" / "results_quantum_parity_sweeps.csv")
    assert df.loc[0, "model"] == "QSVM_Parity_Stage1"
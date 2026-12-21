# src/utils/classical_sweep.py
from datetime import datetime, timezone
import os
from typing import Callable, Iterable, Sequence
import pandas as pd

from utils.sweep_visualizer import generate_sweep_summaries

DEFAULT_OVERSHOOT_STAGES = [
    {"stage": "Stage1", "C": 0.1, "gamma": 0.01, "desc": "Underfitting Baseline"},
    {"stage": "Stage2", "C": 1.0, "gamma": 0.10, "desc": "Moderate / Slight Curvature"},
    {"stage": "Stage3", "C": 10.0, "gamma": 1.00, "desc": "Higher Capacity / Classical Limit"},
    {"stage": "Stage4", "C": 1000.0, "gamma": 10.0, "desc": "High Variance / Over-reaching"},
    {"stage": "Stage5", "C": 100000.0, "gamma": 100.0, "desc": "Max Complexity / Overshoot"},
]


def create_sweep_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")


def build_sweep_summary_row(
    *,
    timestamp: str,
    stage_name: str,
    C_val: float,
    gamma_val,
    metrics: dict,
    fallback_model: str,
    pca_components: int | None = None,
) -> dict:
    row = {
        "timestamp": timestamp,
        "model": metrics.get("model", fallback_model),
        "stage": stage_name,
        "C": C_val,
        "gamma": gamma_val,
        "train_accuracy": metrics.get("train_accuracy"),
        "accuracy": metrics.get("accuracy"),
        "generalization_gap": metrics.get("generalization_gap"),
    }
    if pca_components is not None:
        row["pca"] = pca_components
    return row


def append_sweep_csvs(rows: Sequence[dict], csv_paths: Iterable[str]) -> pd.DataFrame:
    df_sweep = pd.DataFrame(list(rows))
    for path in csv_paths:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path):
            existing_df = pd.read_csv(path)
            df_combined = pd.concat([existing_df, df_sweep], ignore_index=True).drop_duplicates()
            df_combined.to_csv(path, index=False)
        else:
            df_sweep.to_csv(path, index=False)
    return df_sweep


def execute_classical_sweep(
    *,
    root_dir: str,
    family_name: str,
    banner_title: str,
    completion_message: str,
    stages: Sequence[dict],
    dataset_csv_name: str,
    run_stage: Callable[[dict, str, str], tuple[dict, int | None]],
) -> str:
    timestamp = create_sweep_timestamp()
    sweep_output_dir = os.path.join(
        root_dir, "plots", "sweeps", "classical", family_name, timestamp
    )
    os.makedirs(sweep_output_dir, exist_ok=True)

    print("\n======================================================================")
    print(f"{banner_title} [Timestamp: {timestamp}]")
    print("======================================================================")

    results_summary = []
    for step in stages:
        stage_name = step["stage"]
        C_val = step["C"]
        gamma_val = step["gamma"]
        desc = step.get("desc", "")
        pca_note = f"PCA={step['pca']}, " if "pca" in step else ""

        print(f"\n--- Executing {stage_name}: {pca_note}C={C_val}, gamma={gamma_val} ({desc}) ---")
        metrics, pca_components = run_stage(step, timestamp, sweep_output_dir)

        results_summary.append(
            build_sweep_summary_row(
                timestamp=timestamp,
                stage_name=stage_name,
                C_val=C_val,
                gamma_val=gamma_val,
                metrics=metrics,
                fallback_model=f"{family_name}_{stage_name}",
                pca_components=pca_components,
            )
        )

    results_dir = os.path.join(root_dir, "results")
    master_path = os.path.join(results_dir, "results_classical_sweeps.csv")
    dataset_path = os.path.join(results_dir, dataset_csv_name)
    append_sweep_csvs(results_summary, [master_path, dataset_path])

    print("\n======================================================================")
    print(completion_message)
    print("======================================================================\n")

    generate_sweep_summaries(
        csv_path=dataset_path,
        output_dir=sweep_output_dir,
        family_name=family_name,
        timestamp_filter=timestamp,
    )
    return timestamp
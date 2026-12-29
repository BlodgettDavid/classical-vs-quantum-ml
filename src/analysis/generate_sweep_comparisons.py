import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import pandas as pd

# Compute project root relative to this script (src/analysis/ -> root)
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = ROOT_DIR / "results"
BASE_PLOTS_DIR = ROOT_DIR / "plots" / "sweep_comparisons"

REQUIRED_COLUMNS = {"timestamp", "stage", "accuracy"}


def format_batch_timestamp(dt: datetime | None = None) -> str:
    """Format a UTC timestamp suitable for directory names."""
    current = dt.astimezone(timezone.utc) if dt is not None else datetime.now(timezone.utc)
    return current.strftime("%Y-%m-%dT%H-%M-%SZ")


def build_datasets_config(
    results_dir: Path = RESULTS_DIR,
    plots_base_dir: Path = BASE_PLOTS_DIR,
    batch_timestamp: str | None = None,
) -> dict[str, dict[str, Path]]:
    """Build dataset CSV/output mappings for a comparison batch."""
    ts = batch_timestamp or format_batch_timestamp()
    timestamped_plots_dir = plots_base_dir / ts
    return {
        "parity": {
            "classical_csv": results_dir / "results_classical_parity_sweeps.csv",
            "quantum_csv": results_dir / "results_quantum_parity_sweeps.csv",
            "output_dir": timestamped_plots_dir / "parity",
        },
        "breast_cancer": {
            "classical_csv": results_dir / "results_classical_breast_cancer_sweeps.csv",
            "quantum_csv": results_dir / "results_quantum_breast_cancer_sweeps.csv",
            "output_dir": timestamped_plots_dir / "breast_cancer",
        },
    }


BATCH_TIMESTAMP = format_batch_timestamp()
TIMESTAMPED_PLOTS_DIR = BASE_PLOTS_DIR / BATCH_TIMESTAMP
DATASETS = build_datasets_config(
    results_dir=RESULTS_DIR,
    plots_base_dir=BASE_PLOTS_DIR,
    batch_timestamp=BATCH_TIMESTAMP,
)


def _stage_sort_key(stage: object) -> tuple[int, int | str, str]:
    """Sort stage labels naturally (e.g., Stage1 < Stage2 < Stage10)."""
    text = str(stage).strip()
    match = re.search(r"(\d+)$", text)
    if match:
        prefix = text[: match.start()].lower()
        return (0, int(match.group(1)), prefix)
    return (1, text.lower(), text)


def _load_sweep_csv(csv_path: Path, model_name: str, dataset_name: str) -> pd.DataFrame | None:
    """Load and validate a sweep CSV file."""
    try:
        df = pd.read_csv(csv_path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, OSError) as exc:
        print(f"[WARNING] Failed to read {model_name} CSV for '{dataset_name}' ({csv_path}): {exc}")
        return None

    if df.empty:
        print(f"[WARNING] Empty {model_name} sweep log for '{dataset_name}' ({csv_path}).")
        return None

    missing_cols = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing_cols:
        print(
            f"[WARNING] {model_name} CSV for '{dataset_name}' is missing required columns: "
            f"{missing_cols}"
        )
        return None

    df = df.copy()
    df["timestamp"] = df["timestamp"].astype(str).str.strip()
    df["stage"] = df["stage"].astype(str).str.strip()
    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")
    df = df[df["timestamp"] != ""]
    if df.empty:
        print(f"[WARNING] No valid timestamp rows in {model_name} CSV for '{dataset_name}'.")
        return None

    return df


def select_run(
    model_name: str,
    df: pd.DataFrame | None,
    dataset_name: str,
    *,
    non_interactive: bool = False,
    input_fn: Callable[[str], str] = input,
) -> str | None:
    """Handle auto-selection or interactive CLI selection when multiple timestamps exist."""
    if df is None or df.empty or "timestamp" not in df.columns:
        return None

    timestamps = sorted(df["timestamp"].dropna().astype(str).unique(), reverse=True)
    if not timestamps:
        return None

    if len(timestamps) == 1:
        print(
            f"[INFO] [{dataset_name.upper()}] Only one {model_name} sweep found "
            f"({timestamps[0]}). Auto-selecting."
        )
        return timestamps[0]

    if non_interactive:
        print(
            f"[INFO] [{dataset_name.upper()}] Non-interactive mode: auto-selecting latest "
            f"{model_name} sweep ({timestamps[0]})."
        )
        return timestamps[0]

    print(f"\n[SELECTION REQUIRED] Multiple {model_name} sweeps found for {dataset_name}:")
    for idx, ts in enumerate(timestamps, 1):
        print(f"  {idx}) {ts}{' [Latest]' if idx == 1 else ''}")

    while True:
        try:
            choice = input_fn(
                f"Select {model_name} run [1-{len(timestamps)}, default=1]: "
            ).strip()
            if not choice:
                return timestamps[0]
            choice_idx = int(choice) - 1
            if 0 <= choice_idx < len(timestamps):
                return timestamps[choice_idx]
        except ValueError:
            pass
        except (EOFError, KeyboardInterrupt):
            print(
                f"\n[WARNING] Input interrupted for {model_name} ({dataset_name}); "
                f"defaulting to latest ({timestamps[0]})."
            )
            return timestamps[0]
        print("[ERROR] Invalid selection. Please try again.")


def _align_stage_accuracies(df_c_run: pd.DataFrame, df_q_run: pd.DataFrame) -> pd.DataFrame:
    """Align classical and quantum accuracies by stage using natural stage ordering."""
    c_stages = (
        df_c_run.groupby("stage", as_index=False)["accuracy"]
        .mean()
        .rename(columns={"accuracy": "classical_accuracy"})
    )
    q_stages = (
        df_q_run.groupby("stage", as_index=False)["accuracy"]
        .mean()
        .rename(columns={"accuracy": "quantum_accuracy"})
    )

    merged = pd.merge(c_stages, q_stages, on="stage", how="outer")
    merged["_sort_key"] = merged["stage"].map(_stage_sort_key)
    merged = merged.sort_values("_sort_key").drop(columns=["_sort_key"]).reset_index(drop=True)
    return merged


def generate_comparison_report(
    dataset_name: str,
    paths: dict[str, Path],
    *,
    non_interactive: bool = False,
    input_fn: Callable[[str], str] = input,
) -> Path | None:
    """Generate a side-by-side classical vs. quantum accuracy trend plot for one dataset."""
    print(f"\n--- Processing Comparison Summary: {dataset_name.upper()} ---")

    c_csv = Path(paths["classical_csv"])
    q_csv = Path(paths["quantum_csv"])
    out_dir = Path(paths["output_dir"])

    missing = []
    if not c_csv.exists():
        missing.append(str(c_csv))
    if not q_csv.exists():
        missing.append(str(q_csv))

    if missing:
        print(f"[WARNING] Missing sweep logs for '{dataset_name}': {missing}")
        print(
            f"[WARNING] Skipping comparison summary for {dataset_name} "
            "(partial or missing data)."
        )
        return None

    df_c = _load_sweep_csv(c_csv, "Classical", dataset_name)
    df_q = _load_sweep_csv(q_csv, "Quantum", dataset_name)
    if df_c is None or df_q is None:
        print(f"[WARNING] Skipping comparison summary for {dataset_name} (invalid sweep data).")
        return None

    ts_c = select_run(
        "Classical", df_c, dataset_name, non_interactive=non_interactive, input_fn=input_fn
    )
    ts_q = select_run(
        "Quantum", df_q, dataset_name, non_interactive=non_interactive, input_fn=input_fn
    )
    if not ts_c or not ts_q:
        print(f"[WARNING] Could not resolve runs for {dataset_name}. Skipping.")
        return None

    df_c_filtered = df_c[df_c["timestamp"] == ts_c]
    df_q_filtered = df_q[df_q["timestamp"] == ts_q]
    aligned = _align_stage_accuracies(df_c_filtered, df_q_filtered)

    if aligned.empty or aligned[["classical_accuracy", "quantum_accuracy"]].isna().all().all():
        print(f"[WARNING] No numeric accuracy rows to plot for {dataset_name}. Skipping.")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)

    stages = aligned["stage"].tolist()
    x_positions = list(range(len(stages)))

    plt.figure(figsize=(10, 6))
    plt.plot(
        x_positions,
        aligned["classical_accuracy"],
        marker="o",
        linestyle="-",
        label=f"Classical SVM ({ts_c})",
        color="royalblue",
        linewidth=2,
    )
    plt.plot(
        x_positions,
        aligned["quantum_accuracy"],
        marker="s",
        linestyle="--",
        label=f"Quantum QSVM ({ts_q})",
        color="darkorange",
        linewidth=2,
    )

    plt.title(
        f'Classical vs. Quantum Benchmark: {dataset_name.replace("_", " ").title()}',
        fontsize=14,
        fontweight="bold",
    )
    plt.xlabel("Sweep Stages (Increasing Complexity/Parameters)", fontsize=12)
    plt.ylabel("Test Accuracy", fontsize=12)
    plt.xticks(x_positions, stages)
    plt.ylim(-0.05, 1.05)
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.legend(fontsize=10)
    plt.tight_layout()

    output_path = out_dir / f"comparison_{dataset_name}_accuracy_trend.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"[SUCCESS] Generated comparison report saved to: {output_path}")
    return output_path


def main(
    datasets: dict[str, dict[str, Path]] | None = None,
    *,
    non_interactive: bool = False,
    input_fn: Callable[[str], str] = input,
) -> None:
    print("==================================================")
    print("  MLOps Cross-Model Comparison Summary Generator  ")
    print("==================================================")

    target_datasets = datasets if datasets is not None else DATASETS
    for dataset_name, paths in target_datasets.items():
        generate_comparison_report(
            dataset_name,
            paths,
            non_interactive=non_interactive,
            input_fn=input_fn,
        )

    print("\n[INFO] All comparison summary tasks completed.")


if __name__ == "__main__":
    main()
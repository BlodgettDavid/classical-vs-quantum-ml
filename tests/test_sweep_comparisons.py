from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

from src.analysis import generate_sweep_comparisons as gsc


def _write_sweep_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    """Helper to write a sweep CSV with standard columns."""
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return path


def _sample_rows(timestamp: str, base_acc: float = 0.6) -> list[dict[str, object]]:
    """Build Stage1..Stage5 rows for a single sweep timestamp."""
    return [
        {"timestamp": timestamp, "stage": f"Stage{i}", "accuracy": base_acc + 0.02 * i}
        for i in range(1, 6)
    ]


def _patch_matplotlib_legend_capture(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Capture legend labels passed to plt.legend while allowing real PNG output."""
    captured_labels: list[list[str]] = []
    orig_legend = gsc.plt.legend

    def _recording_legend(*args, **kwargs):
        ax = gsc.plt.gca()
        handles, labels = ax.get_legend_handles_labels()
        captured_labels.append(list(labels))
        return orig_legend(*args, **kwargs)

    monkeypatch.setattr(gsc.plt, "legend", _recording_legend)
    return captured_labels


# ---------------------------------------------------------------------------
# 1. Baseline Pair (Single Dataset — parity)
# ---------------------------------------------------------------------------


def test_baseline_pair_parity_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    results_dir = tmp_path / "results"
    plots_dir = tmp_path / "plots" / "sweep_comparisons"
    results_dir.mkdir(parents=True)

    ts_c = "2026-12-28T10-36-55Z"
    ts_q = "2026-12-28T10-39-26Z"

    c_csv = _write_sweep_csv(
        results_dir / "results_classical_parity_sweeps.csv",
        _sample_rows(ts_c, base_acc=0.2),
    )
    q_csv = _write_sweep_csv(
        results_dir / "results_quantum_parity_sweeps.csv",
        _sample_rows(ts_q, base_acc=0.4),
    )
    c_before = c_csv.read_bytes()
    q_before = q_csv.read_bytes()

    captured_labels = _patch_matplotlib_legend_capture(monkeypatch)

    def _fail_if_prompted(_prompt: str) -> str:
        raise AssertionError("input() should not be called for single-timestamp auto-selection")

    datasets = gsc.build_datasets_config(
        results_dir=results_dir,
        plots_base_dir=plots_dir,
        batch_timestamp="2026-12-28T21-45-31Z",
    )

    gsc.main(datasets=datasets, non_interactive=False, input_fn=_fail_if_prompted)

    expected_png = plots_dir / "2026-12-28T21-45-31Z" / "parity" / "comparison_parity_accuracy_trend.png"
    breast_cancer_dir = plots_dir / "2026-12-28T21-45-31Z" / "breast_cancer"

    assert expected_png.is_file()
    assert not breast_cancer_dir.exists()
    assert len(list(plots_dir.rglob("*.png"))) == 1

    assert captured_labels, "Expected legend labels to be recorded"
    legend_text = " | ".join(captured_labels[-1])
    assert ts_c in legend_text
    assert ts_q in legend_text

    assert c_csv.read_bytes() == c_before
    assert q_csv.read_bytes() == q_before

    out = capsys.readouterr().out
    assert "[WARNING]" in out
    assert "breast_cancer" in out


# ---------------------------------------------------------------------------
# 2. Full Batch Baseline (All 4 CSVs)
# ---------------------------------------------------------------------------


def test_full_batch_baseline_all_datasets(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    plots_dir = tmp_path / "plots" / "sweep_comparisons"
    results_dir.mkdir(parents=True)

    for dataset in ("parity", "breast_cancer"):
        _write_sweep_csv(
            results_dir / f"results_classical_{dataset}_sweeps.csv",
            _sample_rows("2026-12-28T10-36-55Z", base_acc=0.7),
        )
        _write_sweep_csv(
            results_dir / f"results_quantum_{dataset}_sweeps.csv",
            _sample_rows("2026-12-28T10-39-26Z", base_acc=0.5),
        )

    batch_ts = gsc.format_batch_timestamp(datetime(2026, 12, 28, 21, 45, 31, tzinfo=timezone.utc))
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}-\d{2}-\d{2}Z", batch_ts)

    datasets = gsc.build_datasets_config(
        results_dir=results_dir,
        plots_base_dir=plots_dir,
        batch_timestamp=batch_ts,
    )
    gsc.main(datasets=datasets, non_interactive=True)

    parity_png = plots_dir / batch_ts / "parity" / "comparison_parity_accuracy_trend.png"
    bc_png = plots_dir / batch_ts / "breast_cancer" / "comparison_breast_cancer_accuracy_trend.png"

    assert parity_png.is_file()
    assert bc_png.is_file()


# ---------------------------------------------------------------------------
# 3. Single-Sided Sweep — Classical Only
# ---------------------------------------------------------------------------


def test_single_sided_classical_only_skips_cleanly(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results_dir = tmp_path / "results"
    plots_dir = tmp_path / "plots" / "sweep_comparisons"
    results_dir.mkdir(parents=True)

    q_csv = results_dir / "results_quantum_parity_sweeps.csv"
    _write_sweep_csv(
        results_dir / "results_classical_parity_sweeps.csv",
        _sample_rows("2026-12-28T10-36-55Z"),
    )

    out_dir = plots_dir / "2026-12-28T21-45-31Z" / "parity"
    paths = {
        "classical_csv": results_dir / "results_classical_parity_sweeps.csv",
        "quantum_csv": q_csv,
        "output_dir": out_dir,
    }

    result = gsc.generate_comparison_report("parity", paths, non_interactive=True)
    assert result is None
    assert not out_dir.exists()

    out = capsys.readouterr().out
    assert "[WARNING]" in out
    assert str(q_csv) in out


# ---------------------------------------------------------------------------
# 4. Single-Sided Sweep — Quantum Only & Subsequent Dataset Continues
# ---------------------------------------------------------------------------


def test_single_sided_quantum_only_in_main_continues_to_next_dataset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results_dir = tmp_path / "results"
    plots_dir = tmp_path / "plots" / "sweep_comparisons"
    results_dir.mkdir(parents=True)

    c_parity_csv = results_dir / "results_classical_parity_sweeps.csv"
    _write_sweep_csv(
        results_dir / "results_quantum_parity_sweeps.csv",
        _sample_rows("2026-12-28T10-39-26Z"),
    )

    _write_sweep_csv(
        results_dir / "results_classical_breast_cancer_sweeps.csv",
        _sample_rows("2026-12-28T10-37-33Z", base_acc=0.9),
    )
    _write_sweep_csv(
        results_dir / "results_quantum_breast_cancer_sweeps.csv",
        _sample_rows("2026-12-28T10-50-26Z", base_acc=0.6),
    )

    batch_ts = "2026-12-28T21-45-31Z"
    datasets = gsc.build_datasets_config(
        results_dir=results_dir,
        plots_base_dir=plots_dir,
        batch_timestamp=batch_ts,
    )

    gsc.main(datasets=datasets, non_interactive=True)

    assert not (plots_dir / batch_ts / "parity").exists()
    bc_png = plots_dir / batch_ts / "breast_cancer" / "comparison_breast_cancer_accuracy_trend.png"
    assert bc_png.is_file()

    out = capsys.readouterr().out
    assert "[WARNING]" in out
    assert str(c_parity_csv) in out


# ---------------------------------------------------------------------------
# 5. Hardening & Edge-Case Matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        "",  # Empty file -> EmptyDataError
        "timestamp,stage\n2026-12-28T10-00-00Z,Stage1\n",  # Missing accuracy column
        "timestamp,stage,accuracy\n",  # Header only -> empty DataFrame
        "timestamp,stage,accuracy\n\"unterminated,Stage1,0.5\n",  # Malformed CSV -> ParserError
    ],
)
def test_load_sweep_csv_guards_invalid_files(
    tmp_path: Path, content: str, capsys: pytest.CaptureFixture[str]
) -> None:
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text(content, encoding="utf-8")

    df = gsc._load_sweep_csv(bad_csv, "Classical", "parity")
    assert df is None
    assert "[WARNING]" in capsys.readouterr().out


def test_non_numeric_accuracy_all_nan_skips_plot(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    results_dir = tmp_path / "results"
    plots_dir = tmp_path / "plots" / "sweep_comparisons"
    results_dir.mkdir(parents=True)

    c_csv = _write_sweep_csv(
        results_dir / "results_classical_parity_sweeps.csv",
        [
            {"timestamp": "2026-12-28T10-00-00Z", "stage": "Stage1", "accuracy": "not-a-number"},
            {"timestamp": "2026-12-28T10-00-00Z", "stage": "Stage2", "accuracy": "N/A"},
        ],
    )
    q_csv = _write_sweep_csv(
        results_dir / "results_quantum_parity_sweeps.csv",
        [
            {"timestamp": "2026-12-28T10-00-00Z", "stage": "Stage1", "accuracy": "bad"},
            {"timestamp": "2026-12-28T10-00-00Z", "stage": "Stage2", "accuracy": None},
        ],
    )
    out_dir = plots_dir / "parity"

    result = gsc.generate_comparison_report(
        "parity",
        {"classical_csv": c_csv, "quantum_csv": q_csv, "output_dir": out_dir},
        non_interactive=True,
    )
    assert result is None
    assert not (out_dir / "comparison_parity_accuracy_trend.png").exists()
    assert "[WARNING]" in capsys.readouterr().out


def test_align_stage_accuracies_outer_join_and_natural_sort() -> None:
    df_c = pd.DataFrame(
        [
            {"stage": "Stage10", "accuracy": 0.90},
            {"stage": "Stage2", "accuracy": 0.70},
            {"stage": "Stage1", "accuracy": 0.60},
        ]
    )
    df_q = pd.DataFrame(
        [
            {"stage": "Stage2", "accuracy": 0.65},
            {"stage": "Stage3", "accuracy": 0.68},
        ]
    )

    aligned = gsc._align_stage_accuracies(df_c, df_q)
    assert aligned["stage"].tolist() == ["Stage1", "Stage2", "Stage3", "Stage10"]

    row_stage1 = aligned.loc[aligned["stage"] == "Stage1"].iloc[0]
    assert row_stage1["classical_accuracy"] == pytest.approx(0.60)
    assert pd.isna(row_stage1["quantum_accuracy"])

    row_stage3 = aligned.loc[aligned["stage"] == "Stage3"].iloc[0]
    assert pd.isna(row_stage3["classical_accuracy"])
    assert row_stage3["quantum_accuracy"] == pytest.approx(0.68)


def test_select_run_non_interactive_picks_latest() -> None:
    df = pd.DataFrame(
        [
            {"timestamp": "2026-12-28T08-00-00Z", "stage": "Stage1", "accuracy": 0.5},
            {"timestamp": "2026-12-28T10-00-00Z", "stage": "Stage1", "accuracy": 0.7},
        ]
    )

    def _should_not_run(_prompt: str) -> str:
        raise AssertionError("input_fn should not be called in non_interactive mode")

    selected = gsc.select_run(
        "Classical", df, "parity", non_interactive=True, input_fn=_should_not_run
    )
    assert selected == "2026-12-28T10-00-00Z"


@pytest.mark.parametrize(
    ("inputs", "expected"),
    [
        ([""], "2026-12-28T10-00-00Z"),
        (["2"], "2026-12-28T08-00-00Z"),
        (["bogus", "99", "1"], "2026-12-28T10-00-00Z"),
    ],
)
def test_select_run_interactive_choices(inputs: list[str], expected: str) -> None:
    df = pd.DataFrame(
        [
            {"timestamp": "2026-12-28T08-00-00Z", "stage": "Stage1", "accuracy": 0.5},
            {"timestamp": "2026-12-28T10-00-00Z", "stage": "Stage1", "accuracy": 0.7},
        ]
    )
    iterator = iter(inputs)
    selected = gsc.select_run(
        "Quantum",
        df,
        "parity",
        non_interactive=False,
        input_fn=lambda _prompt: next(iterator),
    )
    assert selected == expected


@pytest.mark.parametrize("exc_type", [EOFError, KeyboardInterrupt])
def test_select_run_interactive_interrupt_falls_back_to_latest(exc_type: type[BaseException]) -> None:
    df = pd.DataFrame(
        [
            {"timestamp": "2026-12-28T08-00-00Z", "stage": "Stage1", "accuracy": 0.5},
            {"timestamp": "2026-12-28T10-00-00Z", "stage": "Stage1", "accuracy": 0.7},
        ]
    )

    def _raise_interrupt(_prompt: str) -> str:
        raise exc_type()

    selected = gsc.select_run(
        "Classical", df, "breast_cancer", non_interactive=False, input_fn=_raise_interrupt
    )
    assert selected == "2026-12-28T10-00-00Z"
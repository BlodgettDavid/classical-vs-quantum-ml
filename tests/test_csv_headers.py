# tests/test_csv_headers.py
import csv
from pathlib import Path

import pytest

from src.utils.logger import FIELDNAMES

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_csv_headers():
    target_dir = REPO_ROOT / "results"

    if not target_dir.exists():
        pytest.skip(f"Results directory not found: {target_dir}")

    csv_files = sorted(target_dir.glob("*.csv"))

    if not csv_files:
        pytest.skip(f"No CSV files found in {target_dir}")

    for filepath in csv_files:
        with filepath.open(mode="r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                pytest.fail(f"{filepath.name}: CSV file is empty.")

        missing = [col for col in FIELDNAMES if col not in header]
        extra = [col for col in header if col not in FIELDNAMES]

        assert header == FIELDNAMES, (
            f"{filepath.name}: header mismatch "
            f"(expected {FIELDNAMES}, got {header}; "
            f"missing={missing}, extra={extra})"
        )

#############################################################################################
import csv
from pathlib import Path
import pytest

from src.utils.logger import FIELDNAMES  # adjust import if FIELDNAMES lives elsewhere


REPO_ROOT = Path(__file__).resolve().parents[1]
SWEEP_FIELDNAMES = [
    "timestamp",
    "model",
    "stage",
    "C",
    "gamma",
    "train_accuracy",
    "accuracy",
    "generalization_gap",
]


def test_csv_headers():
    target_dir = REPO_ROOT / "results"

    if not target_dir.exists():
        pytest.skip(f"Results directory not found: {target_dir}")

    csv_files = sorted(target_dir.glob("*.csv"))

    if not csv_files:
        pytest.skip(f"No CSV files found in {target_dir}")

    for filepath in csv_files:
        with filepath.open(mode="r", encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            try:
                header = next(reader)
            except StopIteration:
                pytest.fail(f"{filepath.name}: CSV file is empty.")

        expected = (
            SWEEP_FIELDNAMES if filepath.stem.endswith("_sweeps") else FIELDNAMES
        )
        missing = [col for col in expected if col not in header]
        extra = [col for col in header if col not in expected]

        assert header == expected, (
            f"{filepath.name}: header mismatch "
            f"(expected {expected}, got {header}; "
            f"missing={missing}, extra={extra})"
        )
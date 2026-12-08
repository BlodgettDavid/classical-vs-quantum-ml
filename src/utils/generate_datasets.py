# src/utils/generate_datasets.py
# -------------------------------------------------
# Dataset generation script for benchmarks.
# Produces breast cancer, parity (4D, 6D), and Wine (Top 6) datasets.
# -------------------------------------------------

import os
import itertools
import numpy as np
import pandas as pd
import json
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.feature_selection import SelectKBest, f_classif
from qiskit_machine_learning.datasets import ad_hoc_data
from qiskit_machine_learning.utils import algorithm_globals


# -------------------------------------------------
# Resolve absolute path to the data folder
# -------------------------------------------------
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(ROOT_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)


def _validate_parity_dataframe(df: pd.DataFrame, n_bits: int, stressed: bool) -> None:
    """
    Fail-fast gatekeeper for parity datasets before CSV serialization.
    Verifies row count, column names, finite values, binary targets, and parity rule.
    """
    if n_bits < 1:
        raise ValueError(f"n_bits must be >= 1, got {n_bits}")

    expected_rows = 2 ** n_bits
    expected_cols = [f"x{i+1}" for i in range(n_bits)] + ["target"]

    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows for {n_bits}-bit parity, got {len(df)}")

    if list(df.columns) != expected_cols:
        raise ValueError(f"Expected columns {expected_cols}, got {list(df.columns)}")

    numeric_matrix = df.to_numpy(dtype=float)
    if not np.isfinite(numeric_matrix).all():
        raise ValueError("Parity dataframe contains NaN or infinite values")

    targets = df["target"].to_numpy()
    if not np.isin(targets, [0, 1]).all():
        raise ValueError(f"Target column must contain only 0 or 1, got unique values: {np.unique(targets)}")

    expected_targets = np.array(
        [sum(bits) % 2 for bits in itertools.product([0, 1], repeat=n_bits)],
        dtype=int,
    )
    if not np.array_equal(targets.astype(int), expected_targets):
        raise ValueError("Target column does not match bit-parity (sum(bits) % 2) row alignment")

    if not stressed:
        features = df.drop(columns=["target"]).to_numpy()
        if not np.isin(features, [0, 1]).all():
            raise ValueError("Unstressed parity features must contain only binary 0 or 1 values")
        expected_features = np.array(
            [list(bits) for bits in itertools.product([0, 1], repeat=n_bits)],
            dtype=int,
        )
        if not np.array_equal(features.astype(int), expected_features):
            raise ValueError("Unstressed parity feature rows do not match itertools.product bit order")



def _validate_breast_cancer_dataframe(df: pd.DataFrame, expected_cols: list[str]) -> None:
    """
    Fail-fast gatekeeper for breast cancer dataset before CSV serialization.
    Verifies row count, column names, finite values, and binary targets.
    """
    expected_rows = 569
    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows for breast cancer dataset, got {len(df)}")

    if list(df.columns) != expected_cols:
        raise ValueError(f"Expected columns {expected_cols}, got {list(df.columns)}")

    numeric_matrix = df.to_numpy(dtype=float)
    if not np.isfinite(numeric_matrix).all():
        raise ValueError("Breast cancer dataframe contains NaN or infinite values")

    targets = df["target"].to_numpy()
    if not np.isin(targets, [0, 1]).all():
        raise ValueError(f"Target column must contain only 0 or 1, got unique values: {np.unique(targets)}")


def _validate_wine_top6_dataframe(df: pd.DataFrame, expected_cols: list[str]) -> None:
    """
    Fail-fast gatekeeper for wine_top6 dataset before CSV serialization.
    Verifies row count, column names, finite values, and binary targets.
    """
    expected_rows = 130
    if len(df) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows for wine_top6 dataset, got {len(df)}")

    if list(df.columns) != expected_cols:
        raise ValueError(f"Expected columns {expected_cols}, got {list(df.columns)}")

    numeric_matrix = df.to_numpy(dtype=float)
    if not np.isfinite(numeric_matrix).all():
        raise ValueError("wine_top6 dataframe contains NaN or infinite values")

    targets = df["target"].to_numpy()
    if not np.isin(targets, [0, 1]).all():
        raise ValueError(f"Target column must contain only 0 or 1, got unique values: {np.unique(targets)}")


def _validate_ad_hoc_dataframe(
    df: pd.DataFrame,
    n_features: int,
    expected_rows: int,
    split_name: str,
) -> None:
    """
    Fail-fast gatekeeper for an ad_hoc split DataFrame before CSV serialization.
    Verifies row count, column names, finite feature values, and binary targets.
    """
    expected_cols = [f"x{i+1}" for i in range(n_features)] + ["target"]

    if len(df) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows for ad_hoc {split_name} split, got {len(df)}"
        )

    if list(df.columns) != expected_cols:
        raise ValueError(
            f"Expected columns {expected_cols} for ad_hoc {split_name} split, got {list(df.columns)}"
        )

    numeric_matrix = df[[f"x{i+1}" for i in range(n_features)]].to_numpy(dtype=float)
    if not np.isfinite(numeric_matrix).all():
        raise ValueError(f"ad_hoc {split_name} feature columns contain NaN or infinite values")

    targets = df["target"].to_numpy()
    if not np.isin(targets, [0, 1]).all():
        raise ValueError(
            f"Target column in ad_hoc {split_name} split must contain only 0 or 1, "
            f"got unique values: {np.unique(targets)}"
        )

def _normalize_binary_labels(labels) -> np.ndarray:
    """Normalize labels to integer 0/1 from either {0, 1} or {-1, 1} arrays."""
    arr = np.asarray(labels)
    unique_vals = set(np.unique(arr).tolist())
    if unique_vals == {-1, 1} or unique_vals == {-1.0, 1.0}:
        return ((arr + 1) // 2).astype(int)
    return arr.astype(int)


def save_ad_hoc(
    n: int = 2,
    training_size: int = 20,
    test_size: int = 10,
    gap: float = 0.3,
    seed: int = 42,
):
    """
    Generate and validate separate train and test CSVs for a synthetic
    ZZFeatureMap-separable ad_hoc dataset, plus a sidecar metadata file.
    """
    if n < 2:
        raise ValueError(f"n must be >= 2, got {n}")
    if training_size < 1 or test_size < 1:
        raise ValueError("training_size and test_size must both be >= 1")
    if gap < 0:
        raise ValueError(f"gap must be non-negative, got {gap}")

    algorithm_globals.random_seed = int(seed)
    train_features, train_labels, test_features, test_labels = ad_hoc_data(
        training_size=training_size,
        test_size=test_size,
        n=n,
        gap=gap,
        one_hot=False,
    )

    feature_cols = [f"x{i+1}" for i in range(n)]
    train_df = pd.DataFrame(train_features, columns=feature_cols)
    train_df["target"] = _normalize_binary_labels(train_labels)

    test_df = pd.DataFrame(test_features, columns=feature_cols)
    test_df["target"] = _normalize_binary_labels(test_labels)

    # ad_hoc_data returns balanced binary classes: training_size per class -> 2 * training_size rows
    expected_train_rows = 2 * training_size
    expected_test_rows = 2 * test_size

    _validate_ad_hoc_dataframe(
        train_df, n_features=n, expected_rows=expected_train_rows, split_name="train"
    )
    _validate_ad_hoc_dataframe(
        test_df, n_features=n, expected_rows=expected_test_rows, split_name="test"
    )

    stem = "ad_hoc"
    train_csv_path = os.path.join(DATA_DIR, f"{stem}_train.csv")
    test_csv_path = os.path.join(DATA_DIR, f"{stem}_test.csv")
    meta_path = os.path.join(DATA_DIR, f"{stem}.meta.json")

    train_df.to_csv(train_csv_path, index=False)
    test_df.to_csv(test_csv_path, index=False)

    metadata = {
        "dataset": stem,
        "n_features": n,
        "training_size_per_class": training_size,
        "test_size_per_class": test_size,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "files": {
            "train": f"{stem}_train.csv",
            "test": f"{stem}_test.csv",
        },
        "gap": float(gap),
        "seed": int(seed),
        "target_values": [0, 1],
        "source": "qiskit_machine_learning.datasets.ad_hoc_data",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(
        f"[generate_datasets] wrote {stem}_train.csv, {stem}_test.csv, and {stem}.meta.json to: {DATA_DIR}"
    )


# -------------------------------------------------
# 1. Breast cancer dataset
# -------------------------------------------------
def save_breast_cancer(noise_scale=0.1, seed=42):
    """
    Save the breast cancer dataset and validate it before writing.
    Adds deterministic Gaussian noise to features if noise_scale > 0.
    """
    if noise_scale is None or noise_scale < 0:
        raise ValueError(f"noise_scale must be non-negative, got {noise_scale}")

    data = load_breast_cancer()
    feature_cols = list(data.feature_names)
    expected_cols = feature_cols + ["target"]

    df = pd.DataFrame(data.data, columns=feature_cols)
    df["target"] = data.target

    if noise_scale > 0:
        rng = np.random.default_rng(seed)
        features = df[feature_cols].astype(float).to_numpy()
        noisy_features = features + noise_scale * rng.standard_normal(size=features.shape)
        df = pd.DataFrame(noisy_features, columns=feature_cols)
        df["target"] = data.target

    _validate_breast_cancer_dataframe(df, expected_cols=expected_cols)

    stem = "breast_cancer"
    csv_path = os.path.join(DATA_DIR, f"{stem}.csv")
    meta_path = os.path.join(DATA_DIR, f"{stem}.meta.json")

    df.to_csv(csv_path, index=False)

    metadata = {
        "dataset": stem,
        "rows": len(df),
        "n_features": len(feature_cols),
        "noise_scale": float(noise_scale),
        "seed": int(seed) if noise_scale > 0 else None,
        "target_values": [0, 1],
        "source": "sklearn.datasets.load_breast_cancer",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[generate_datasets] wrote {stem}.csv and {stem}.meta.json to: {DATA_DIR}")

# -------------------------------------------------
# 2. Parity dataset generator
# -------------------------------------------------
def save_parity(n_bits, stressed=False, noise_scale=0.1, seed=42):
    """
    Generate an n-bit parity dataset and validate it before saving.
    Each row follows itertools.product([0, 1], repeat=n_bits) with target = sum(x) % 2.
    If stressed=True, adds deterministic Gaussian noise scaled by noise_scale.
    """
    if noise_scale is None or noise_scale < 0:
        raise ValueError(f"noise_scale must be non-negative, got {noise_scale}")

    bit_tuples = list(itertools.product([0, 1], repeat=n_bits))
    feature_cols = [f"x{i+1}" for i in range(n_bits)]
    expected_targets = [sum(bits) % 2 for bits in bit_tuples]

    rows = [list(bits) + [target] for bits, target in zip(bit_tuples, expected_targets)]
    df = pd.DataFrame(rows, columns=feature_cols + ["target"])

    if stressed:
        rng = np.random.default_rng(seed)
        features = df[feature_cols].astype(float).to_numpy()
        noisy_features = features + noise_scale * rng.standard_normal(size=features.shape)
        df = pd.DataFrame(noisy_features, columns=feature_cols)
        df["target"] = expected_targets

    _validate_parity_dataframe(df, n_bits=n_bits, stressed=stressed)

    stem = f"parity{n_bits}d{'_stressed' if stressed else ''}"
    csv_path = os.path.join(DATA_DIR, f"{stem}.csv")
    meta_path = os.path.join(DATA_DIR, f"{stem}.meta.json")

    df.to_csv(csv_path, index=False)

    metadata = {
        "dataset": stem,
        "n_bits": n_bits,
        "rows": len(df),
        "stressed": bool(stressed),
        "noise_scale": float(noise_scale) if stressed else 0.0,
        "seed": int(seed) if stressed else None,
        "target_rule": "sum(bits) % 2",
        "bit_order": "itertools.product([0, 1], repeat=n_bits)",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[generate_datasets] wrote {stem}.csv and {stem}.meta.json to: {DATA_DIR}")

# -------------------------------------------------
# 3. Wine (Top 6 Features) binary dataset generator
# -------------------------------------------------
def save_wine_top6():
    """
    Save a binary subset (classes 0 and 1) of the Wine dataset reduced
    to the top 6 continuous features via ANOVA F-score (SelectKBest),
    validated before writing CSV and sidecar metadata.
    Target shape: 130 samples x 6 features + 1 target column.
    """
    raw_data = load_wine(as_frame=True)
    df = raw_data.frame

    # Filter to binary classification (Classes 0 and 1)
    binary_df = df[df["target"].isin([0, 1])].copy()
    X = binary_df.drop(columns=["target"])
    y = binary_df["target"]

    # Select top 6 features using ANOVA F-value
    selector = SelectKBest(score_func=f_classif, k=6)
    selector.fit(X, y)
    selected_cols = X.columns[selector.get_support()].tolist()
    expected_cols = selected_cols + ["target"]

    # Build final dataframe matching project standards
    final_df = binary_df[selected_cols].copy()
    final_df["target"] = y.values

    _validate_wine_top6_dataframe(final_df, expected_cols=expected_cols)

    stem = "wine_top6"
    csv_path = os.path.join(DATA_DIR, f"{stem}.csv")
    meta_path = os.path.join(DATA_DIR, f"{stem}.meta.json")

    final_df.to_csv(csv_path, index=False)

    metadata = {
        "dataset": stem,
        "rows": len(final_df),
        "n_features": len(selected_cols),
        "selected_features": selected_cols,
        "feature_selection": "SelectKBest(score_func=f_classif, k=6)",
        "target_values": [0, 1],
        "source": "sklearn.datasets.load_wine",
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"[generate_datasets] wrote {stem}.csv and {stem}.meta.json to: {DATA_DIR}")



# -------------------------------------------------
# Main execution
# -------------------------------------------------
if __name__ == "__main__":
    save_breast_cancer()  # default noise_scale=0.1
    save_parity(4, stressed=True)   # default noise_scale=0.1
    save_parity(6, stressed=True)
    save_parity(4, stressed=False)
    save_parity(6, stressed=False)
    save_wine_top6()  # 130 samples x 6 features (Tractable QSVM benchmark)
    save_ad_hoc()  # defaults: n=2, training_size=20, test_size=10, gap=0.3, seed=42
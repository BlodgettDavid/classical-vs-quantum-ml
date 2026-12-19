# src/utils/data_loader.py
import os
from typing import Dict, Tuple, Union
import pandas as pd
from src.utils.config_loader import load_config

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(ROOT_DIR, "data")


def list_available_datasets() -> list:
    """List all CSV files currently available in the data directory."""
    if not os.path.exists(DATA_DIR):
        return []
    return sorted(f for f in os.listdir(DATA_DIR) if f.endswith(".csv"))


def dataset_to_filename(name: str) -> str:
    """Map an unsplit dataset key or CSV filename to its path in DATA_DIR."""
    filename = name if name.endswith(".csv") else f"{name}.csv"
    csv_path = os.path.join(DATA_DIR, filename)

    if not os.path.exists(csv_path):
        available = list_available_datasets()
        raise FileNotFoundError(
            f"Dataset '{name}' not found at {csv_path}. Available datasets: {available}"
        )
    return csv_path


def _split_xy(df: pd.DataFrame, source_label: str) -> Tuple[pd.DataFrame, pd.Series]:
    """Validate 'target' column presence and split DataFrame into (X, y)."""
    if "target" not in df.columns:
        raise KeyError(f"Expected 'target' column in {source_label}, but found: {list(df.columns)}")
    if df.empty:
        raise ValueError(f"Dataset at {source_label} is empty.")
    X = df.drop(columns=["target"])
    y = df["target"]
    return X, y


def load_dataset_by_key(dataset_key: str) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Loads a single-file unsplit dataset CSV by key/name, returning (X, y).
    """
    csv_path = dataset_to_filename(dataset_key)
    df = pd.read_csv(csv_path)
    return _split_xy(df, csv_path)


def load_split_dataset(
    dataset_key: str,
    train_file: str | None = None,
    test_file: str | None = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    """
    Loads pre-split train and test CSVs and returns (X_train, y_train, X_test, y_test)
    with matching feature columns.
    """
    train_name = train_file or f"{dataset_key}_train.csv"
    test_name = test_file or f"{dataset_key}_test.csv"

    train_path = dataset_to_filename(train_name)
    test_path = dataset_to_filename(test_name)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train, y_train = _split_xy(train_df, train_path)
    X_test, y_test = _split_xy(test_df, test_path)

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            f"Feature column mismatch between {train_path} ({list(X_train.columns)}) "
            f"and {test_path} ({list(X_test.columns)})"
        )

    return X_train, y_train, X_test, y_test


def load_dataset_from_config(
    config_name: str,
) -> Tuple[Union[pd.DataFrame, Dict[str, pd.DataFrame]], dict]:
    """
    Loads dataset data specified in the targeted config file.
    Returns (train/test dict for split configs or DataFrame for unsplit configs, config dict).
    """
    cfg = load_config(config_name)
    ds_key = cfg.get("dataset_name") or cfg.get("dataset")
    if not ds_key:
        raise ValueError(
            f"No 'dataset_name' or 'dataset' specified in configuration '{config_name}'."
        )

    if cfg.get("train_file") or cfg.get("test_file"):
        X_train, y_train, X_test, y_test = load_split_dataset(
            ds_key,
            train_file=cfg.get("train_file"),
            test_file=cfg.get("test_file"),
        )
        train_df = X_train.copy()
        train_df["target"] = y_train
        test_df = X_test.copy()
        test_df["target"] = y_test
        return {"train": train_df, "test": test_df}, cfg

    csv_path = dataset_to_filename(ds_key)
    df = pd.read_csv(csv_path)
    _split_xy(df, csv_path)
    return df, cfg
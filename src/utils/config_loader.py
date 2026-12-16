# src/utils/config_loader.py
import os
import yaml


def load_config(config_name: str, dataset_key=None):
    """
    Loads a configuration YAML file from config/templates/.

    Dynamically routes dataset keys through 'classical_svm', 'datasets', or top-level.
    """
    if not config_name:
        raise ValueError("config_name must be provided.")

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    templates_dir = os.path.realpath(os.path.join(repo_root, "config", "templates"))

    normalized = config_name.strip().replace("\\", "/")
    for prefix in ("config/templates/", "templates/"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
            break

    if not normalized.endswith((".yaml", ".yml")):
        normalized += ".yaml"

    config_path = os.path.realpath(os.path.join(templates_dir, normalized))
    if os.path.commonpath([templates_dir, config_path]) != templates_dir:
        raise ValueError(
            f"Config path '{config_name}' must resolve inside '{templates_dir}'."
        )

    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found at: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        full_config = yaml.safe_load(f)

    if dataset_key:
        section = (
            full_config.get("datasets")
            or full_config.get("classical_svm")
            or full_config
        )
        if dataset_key not in section:
            raise KeyError(
                f"Dataset key '{dataset_key}' not found in configuration file '{config_name}'."
            )
        return section[dataset_key]

    return full_config
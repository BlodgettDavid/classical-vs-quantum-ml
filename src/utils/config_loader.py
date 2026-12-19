# src/utils/config_loader.py
import os
import yaml

CLASSICAL_SVM_REQUIRED_TOP_KEYS = (
    "dataset_name",
    "split_ratio",
    "random_state",
    "scale_data",
    "pca_components",
    "svm_params",
)
CLASSICAL_SVM_REQUIRED_SVM_KEYS = ("kernel", "C", "gamma", "degree")

def validate_required_keys(cfg: dict, required_keys, section_name: str = "config") -> dict:
    if not isinstance(cfg, dict):
        raise ValueError(f"Expected mapping for {section_name}, got {type(cfg).__name__}.")
    missing = [k for k in required_keys if k not in cfg or cfg[k] is None]
    if missing:
        raise KeyError(f"Missing required keys in {section_name}: {missing}")
    return cfg


def load_config(config_name: str, dataset_key=None, required_keys=None):
    """
    Loads a configuration YAML file from app/config/templates/.
    """
    if not config_name:
        raise ValueError("config_name must be provided.")

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    templates_dir = os.path.realpath(os.path.join(repo_root, "config", "templates"))

    normalized = config_name.strip().replace("\\", "/")
    for prefix in ("app/config/templates/", "config/templates/", "templates/"):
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

    if required_keys:
        validate_required_keys(full_config, required_keys, section_name=config_name)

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
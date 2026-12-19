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


def validate_classical_svm_config(cfg: dict) -> dict:
    """Validate and unpack a classical SVM configuration dictionary."""
    if not isinstance(cfg, dict):
        raise ValueError("Loaded configuration must be a mapping/dictionary.")

    validate_required_keys(cfg, CLASSICAL_SVM_REQUIRED_TOP_KEYS, section_name="classical_svm")

    dataset = cfg["dataset_name"]
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("Config 'dataset_name' must be a non-empty string.")

    split_ratio = cfg["split_ratio"]
    if (
        isinstance(split_ratio, bool)
        or not isinstance(split_ratio, (int, float))
        or not (0.0 < split_ratio < 1.0)
    ):
        raise ValueError("Config 'split_ratio' must be a number strictly between 0 and 1.")

    random_state = cfg["random_state"]
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError("Config 'random_state' must be an integer.")

    scale_data = cfg["scale_data"]
    if not isinstance(scale_data, bool):
        raise ValueError("Config 'scale_data' must be a boolean.")

    pca_components = cfg["pca_components"]
    if not isinstance(pca_components, list) or len(pca_components) == 0:
        raise ValueError("Config 'pca_components' must be a non-empty list.")

    svm_params = cfg["svm_params"]
    if not isinstance(svm_params, dict):
        raise ValueError("Config 'svm_params' must be a dictionary.")

    validate_required_keys(svm_params, CLASSICAL_SVM_REQUIRED_SVM_KEYS, section_name="svm_params")

    c_default = svm_params["C"]
    if isinstance(c_default, bool) or not isinstance(c_default, (int, float)) or c_default <= 0:
        raise ValueError("Config 'svm_params.C' must be a positive number.")

    degree = svm_params["degree"]
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 1:
        raise ValueError("Config 'svm_params.degree' must be a positive integer.")

    kernel = svm_params["kernel"]
    if not isinstance(kernel, str) or not kernel.strip():
        raise ValueError("Config 'svm_params.kernel' must be a non-empty string.")

    return {
        "dataset_name": dataset,
        "split_ratio": float(split_ratio),
        "random_state": random_state,
        "scale_data": scale_data,
        "pca_components": pca_components,
        "svm_params": svm_params,
        "kernel": kernel,
        "C": float(c_default),
        "gamma": svm_params["gamma"],
        "degree": degree,
    }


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
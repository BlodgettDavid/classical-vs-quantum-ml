# tests/test_config_integration.py
import pytest

from src.utils.config_loader import load_config

TEMPLATE_PATHS = [
    "config/templates/classical_svm_parity.yaml",
    "config/templates/classical_svm_breastcancer.yaml",
    "config/templates/quantum_svm_parity.yaml",
    "config/templates/quantum_svm_breastcancer.yaml",
]


@pytest.mark.parametrize("template_path", TEMPLATE_PATHS)
def test_template_loading(template_path):
    cfg = load_config(template_path)
    assert isinstance(cfg, dict)
    assert cfg.get("dataset_name")


def test_template_interface():
    cfg_cl_parity = load_config("config/templates/classical_svm_parity.yaml")
    assert cfg_cl_parity["dataset_name"] == "parity4d_stressed"
    assert cfg_cl_parity["svm_params"]["kernel"] == "rbf"

    cfg_cl_bc = load_config("config/templates/classical_svm_breastcancer.yaml")
    assert cfg_cl_bc["dataset_name"] == "breast_cancer"
    assert cfg_cl_bc["scale_data"] is True
    assert cfg_cl_bc["pca_components"] == [2]
    assert cfg_cl_bc["svm_params"]["kernel"] == "linear"

    cfg_q_parity = load_config("config/templates/quantum_svm_parity.yaml")
    assert cfg_q_parity["dataset_name"] == "parity4d_stressed"
    assert cfg_q_parity["quantum_params"]["feature_map"] == "ZZFeatureMap"

    cfg_q_bc = load_config("config/templates/quantum_svm_breastcancer.yaml")
    assert cfg_q_bc["dataset_name"] == "breast_cancer"
    assert cfg_q_bc["quantum_params"]["feature_map"] == "PauliFeatureMap"
# Quantum vs Classical SVM Benchmarking Pipeline

This repository provides a clean, reproducible, end-to-end MLOps benchmarking pipeline comparing classical Support Vector Machines (SVM) with Quantum Support Vector Machines (QSVM) using Qiskit Machine Learning. The project is designed for students, educators, and researchers to explore quantum kernel methods, dataset structures (parity vs. real-world clinical data), feature mapping, and performance trade-offs under rigorous experimental conditions.

## Project Goals & Regimes

This pipeline evaluates three primary regimes of quantum vs. classical performance:

1. Quantum Advantage / Challenge
   Evaluates non-linear parity structures (e.g., parity4d_stressed, parity6d_stressed) where classical RBF kernel SVMs struggle without specialized higher-order feature transformations.

2. Quantum Neutrality
   QSVM achieves comparable test accuracy to classical SVM after PCA reduces feature dimensionality on real-world datasets (e.g., breast_cancer.csv, wine_top6.csv).

3. Resource Trade-off (Quantum Disadvantage)
   QSVM exhibits significantly higher runtime latency (seconds to minutes vs. milliseconds) and varying support vector densities compared to classical SVM.

*All quantum evaluations execute on Qiskit statevector simulators—no physical quantum hardware is required.*

## Repository Structure

    classical-vs-quantum-ml/
    ├── .devcontainer/
    ├── .dockerignore
    ├── .gitattributes
    ├── .gitignore
    ├── Dockerfile
    ├── docker-compose.yml
    ├── LICENSE
    ├── README.md
    ├── requirements.txt
    ├── config/
    │   ├── classical_svm.yaml
    │   ├── quantum_svm.yaml
    │   └── templates/
    │       ├── classical_svm_ad_hoc.yaml
    │       ├── classical_svm_breastcancer.yaml
    │       ├── classical_svm_parity.yaml
    │       ├── classical_svm_wine_top6.yaml
    │       ├── quantum_svm_ad_hoc.yaml
    │       ├── quantum_svm_breastcancer.yaml
    │       ├── quantum_svm_parity.yaml
    │       └── quantum_svm_wine_top6.yaml
    ├── data/
    │   ├── ad_hoc.meta.json
    │   ├── ad_hoc_test.csv
    │   ├── ad_hoc_train.csv
    │   ├── breast_cancer.csv
    │   ├── breast_cancer.meta.json
    │   ├── parity3d.csv
    │   ├── parity3d.meta.json
    │   ├── parity4d.csv
    │   ├── parity4d.meta.json
    │   ├── parity4d_stressed.csv
    │   ├── parity4d_stressed.meta.json
    │   ├── parity6d.csv
    │   ├── parity6d.meta.json
    │   ├── parity6d_stressed.csv
    │   ├── parity6d_stressed.meta.json
    │   ├── wine_top6.csv
    │   └── wine_top6.meta.json
    ├── plots/
    │   ├── global_reports/
    │   ├── runs/
    │   └── sweeps/
    ├── results/
    │   └── .gitkeep (Stores generated execution CSV logs)
    ├── src/
    │   ├── __init__.py
    │   ├── analysis/
    │   ├── experiments/
    │   ├── phase1/
    │   ├── phase2/
    │   ├── phase3/
    │   └── utils/
    │       └── quantum_pipeline.py
    └── tests/
        ├── test_classical_hardening.py
        ├── test_classical_svm_smoke.py
        ├── test_config_integration.py
        ├── test_csv_headers.py
        ├── test_quantum_hardening.py
        ├── test_quantum_svc_wrapper.py
        ├── test_quantum_svm_smoke.py
        ├── test_quantum_sweeps_hardening.py
        ├── test_quantum_sweeps_smoke.py
        └── test_sweep_comparisons.py

## Environment Setup & Execution

To ensure complete environment parity and eliminate local dependency drift across Windows and Mac operating systems, this project utilizes **VS Code Dev Containers** powered by Docker.

### Line Endings & Git Hygiene
Text files are standardized to `LF` via `.gitattributes` (`* text=auto eol=lf`, with explicit `crlf` overrides for `.ps1`/`.bat` and `binary` for assets). If you work on Windows with Docker Desktop host mounts, unset any repo-local `core.autocrlf` override (`git config --local --unset core.autocrlf`) and verify attributes with `git check-attr` rather than relying on mount display output.

### Option A: Recommended (VS Code Dev Containers)
> **Disk Space Heads-Up:** Ensure you have at least ~5 GB of free disk space on your host drive before running a cold container build, as temporary image layers can temporarily spike disk usage prior to cleanup.

1. Ensure you have Docker Desktop installed and running on your host machine (Windows or macOS).
2. Install the **Dev Containers** extension in VS Code *(optional: you can ignore or dismiss VS Code prompts to install the separate Docker / Container Tools extension, as it is not required for this workflow)*.
3. Open the repository folder in VS Code. When prompted ("Folder contains a Dev Container configuration. Open in Container?"), click Reopen in Container.
   (Alternatively, press `F1` and select `Dev Containers: Reopen in Container`).
4. Once the bottom-left corner indicates "Dev Container: classical vs. quantum ml", open the integrated terminal (`Ctrl + ~` on Windows/Linux or `Cmd + ~` on Mac) which will be active directly inside the standardized Linux environment at `/app`.

#### Detaching & Working on Other Projects
Because VS Code occasionally restores your previous window session on launch, you might find VS Code trying to reconnect to this container even when working on unrelated folders. To exit and work locally:
1. Click the blue remote badge in the bottom-left corner of the window (`Dev Container: classical vs. quantum ml`).
2. Select **Reopen Folder Locally** (or **Close Remote Connection**).
3. Open any other local folder via `File > Open Folder`.
*(Tip: You can also permanently stop VS Code from auto-rebooting last remote sessions by searching for `window.restoreWindows` in your settings and setting it to `none`).*

### External Terminal Attachment (Optional)
If the container is actively running via VS Code and you need to open a secondary command prompt or terminal outside of VS Code (on either Windows or macOS), you can attach directly using the project's explicit container name:

    docker exec -it classical-vs-quantum-ml-env /bin/bash

> **Note:** A dedicated command-line workflow guide for running and managing the Docker environment outside of VS Code (including container lifecycle and disk-cleanup commands) is planned for an upcoming course documentation update.

### Option B: Manual Local Setup (Python 3.11)
If running locally without Docker, ensure Python 3.11 is installed to guarantee binary wheel compatibility with scipy, qiskit, and symengine:

    git clone https://github.com/BlodgettDavid/classical-vs-quantum-ml.git
    cd classical-vs-quantum-ml

    # Create and activate virtual environment
    python -m venv .venv311
    # On Windows: .venv311\Scripts\Activate
    # On Mac/Linux: source .venv311/bin/activate

    # Install dependencies
    python -m pip install --upgrade pip
    pip install -r requirements.txt

## Execution & Workflow Commands

All scripts should be executed as modules from the root directory to preserve relative import paths.

> **Output Routing:** Baseline single runs save plots under `plots/runs/`, while hyperparameter sweep runs save plots under `plots/sweeps/`.
>
> **Headless Plotting:** The dev container typically runs non-interactively without opening windows, but prefixing commands with `MPLBACKEND=Agg` is good practice for CI, cron/batch jobs, or environments where Matplotlib might otherwise pick a GUI backend.

### 1. Phase 1: Classical Single Runs
    MPLBACKEND=Agg python -m src.phase1.SVM_Parity
    MPLBACKEND=Agg python -m src.phase1.SVM_BreastCancer_PCA

### 2. Phase 2 & 3: Quantum Single Runs
    MPLBACKEND=Agg python -m src.phase2.QSVM_Parity
    MPLBACKEND=Agg python -m src.phase3.QSVM_BreastCancer_PCA

### 3. Hyperparameter Sweeps
Run multi-configuration grid searches across kernels, parameters, and feature maps:

    MPLBACKEND=Agg python -m src.experiments.run_classical_parity_sweep
    MPLBACKEND=Agg python -m src.experiments.run_classical_breast_cancer_pca_sweep
    MPLBACKEND=Agg python -m src.experiments.run_quantum_parity_sweep
    MPLBACKEND=Agg python -m src.experiments.run_quantum_breast_cancer_pca_sweep

### 4. Cross-Sweep & Global Aggregation Reports
Generate cross-experiment visualizations and high-level benchmarking figures across all completed runs (run `generate_sweep_comparisons` after both classical and quantum sweeps have been generated for a dataset):

```bash
MPLBACKEND=Agg python -m src.analysis.generate_sweep_comparisons
MPLBACKEND=Agg python -m src.utils.global_reports_visualizer
```

## Schema Guardrails & Validation

Run the `pytest` suite from the repository root (`/app`) using `python -m pytest` so `src.*` imports resolve cleanly (use `MPLBACKEND=Agg` in headless environments):

    MPLBACKEND=Agg python -m pytest -v

The test suite currently covers:
- `tests/test_classical_hardening.py`: Classical SVM helper guards, kernel/gamma resolution, config validation, path-traversal protection, data-loader checks, logger routing, and parity/breast-cancer evaluation contracts.
- `tests/test_classical_svm_smoke.py`: End-to-end smoke checks for classical SVC kernels, gamma modes, parity/breast-cancer templates, and headless visualizer output.
- `tests/test_config_integration.py`: Template loading and expected dataset, kernel, and feature-map configuration contracts.
- `tests/test_csv_headers.py`: CSV output header alignment against `FIELDNAMES` in `src/utils/logger.py` and `SWEEP_FIELDNAMES` for `*_sweeps.csv`.
- `tests/test_quantum_hardening.py`: Quantum pipeline hardening contracts, including `QuantumSVCWrapper` single-class bypass, strict 4D boundary projection (`None`), `resolve_quantum_runtime_config` validation/precedence and backend defaults, `resolve_quantum_run_context` baseline vs. sweep routing, `build_quantum_metrics` normalization and exact `FIELDNAMES` alignment, `load_quantum_dataset` fallback, `plot_qsvm_decision_boundary` `allow_fallback` behavior, and `evaluate_quantum_model` metadata/zero-division guards.
- `tests/test_quantum_svc_wrapper.py`: Binary precomputed `SVC` grid predictions and single-class fallback behavior for `QuantumSVCWrapper`.
- `tests/test_quantum_svm_smoke.py`: Smoke tests for quantum parity fallback, feature maps, metric building, and logging.
- `tests/test_quantum_sweeps_hardening.py`: Hardening checks for sweep timestamp formatting, metric/PCA normalization, deduplicated CSV appending, and fallback output routing.
- `tests/test_quantum_sweeps_smoke.py`: Smoke tests for quantum parity/breast-cancer sweeps and headless sweep visualization.
- `tests/test_sweep_comparisons.py`: Cross-sweep comparison contracts, including baseline pairing, single-sided and missing-dataset skips, invalid/all-NaN CSV guards, outer-join natural stage sorting, and interactive/non-interactive run selection.

## Key Learning Outcomes

- Model Comparison: Compare classical and quantum kernel architectures under standardized evaluation metrics.
- Dimensionality Reduction: Analyze the impact of PCA pre-processing on quantum statevector simulation scalability.
- Modular Pipeline Architecture: Gain experience with config-driven experiment tracking, automated logging, and decoupled visualization layers.
- Containerized Parity: Experience reproducible development workflows using Docker and VS Code Dev Containers.
# Implementation Plan - Phase 2: Predictive Maintenance (PdM) Foundations

This plan focuses on setting up the ML infrastructure, performing initial EDA on the Scania Component X dataset, and outlining the path forward for Feature Engineering and Model Training.

## User Review Required

> [!IMPORTANT]
> **Data Sampling**: I will start with a 10% sample of `train_operational_readouts.csv` to ensure efficient iteration while maintaining sufficient statistical representation for EDA. I will verify the logic on this sample before outlining the full-scale processing.

> [!NOTE]
> **Custom Pipeline vs PyCaret**: As requested, I will avoid PyCaret and use custom Scikit-learn, XGBoost, and LightGBM logic to provide better visibility into the underlying mechanics.

## Proposed Steps

### 1. Dependency Management
- **Description**: Update `pyproject.toml` to remove `pycaret` and add core ML/Data science libraries.
- **Files**: `pyproject.toml`
- **Verification**: `uv lock` (or equivalent) to ensure dependencies resolve.

### 2. Implement 01_eda.ipynb (Sampling Phase)
- **Description**: Create the first notebook to explore the dataset using a 10% sample.
- **Tasks**:
    - Load 10% sample of `train_operational_readouts.csv`.
    - Join with `train_tte.csv` and `train_specifications.csv`.
    - Analyze class imbalance (`in_study_repair`).
    - Visualize histogram features and numerical sensor trends.
    - Document initial findings (learnings).
- **Files**: `notebooks/01_eda.ipynb`
- **Verification**: Notebook execution results (plots and summaries).

### 3. Brainstorm & Outline 02_feature_engineering.ipynb
- **Description**: Provide "executable outcomes" for feature engineering based on EDA.
- **Tasks**:
    - Identify key features to extract (last readout, rolling means, histogram deltas).
    - Outline the processing pipeline for the 1.2GB dataset (chunking strategy).
- **Files**: `notebooks/02_feature_engineering.ipynb` (stubs/outline)

### 4. Brainstorm & Outline 03_model_training.ipynb
- **Description**: Provide "executable outcomes" for model training based on the PdM requirements (cost matrix).
- **Tasks**:
    - Define the multi-class objective.
    - Define the custom cost function (IDA Challenge cost matrix).
    - Outline the training and evaluation strategy.
- **Files**: `notebooks/03_model_training.ipynb` (stubs/outline)

### 5. Documentation Update
- **Description**: Update `README.md` to reflect the current state of Phase 2 and the sampling strategy.
- **Files**: `README.md`

## Verification Plan

### Automated Tests
- `uv sync` to verify environment.
- Run `01_eda.ipynb` and verify all cells execute without error.

### Manual Verification
- Review the visualizations in `01_eda.ipynb`.
- Confirm the sampling logic is correct (random seed for reproducibility).

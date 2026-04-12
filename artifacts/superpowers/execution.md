### Step: Implement 01_eda.ipynb and ML Setup
- **Files changed**: `pyproject.toml`, `notebooks/01_eda.ipynb`, `README.md`
- **What changed**: 
    - Replaced PyCaret with core ML libraries (`sklearn`, `xgboost`, `lightgbm`).
    - Implemented 10% sampling logic for the 1.2GB dataset.
    - Identified anonymized sensor columns (8 counters, 6 histograms).
    - Mapped multi-class validation labels (`class_label`).
- **Verification**: `uv run` on EDA logic script and notebook JSON generation.
- **Result**: PASS

"""
profiles.py

Load Component X readout trajectories to provide degradation profiles for the
simulator. This file is tolerant to missing data files and will provide
reasonable fallbacks so the simulator can run even without the full dataset.
"""
from functools import lru_cache
from pathlib import Path
import pandas as pd
from typing import List
import joblib

DATA_PATH = Path(".data/component_x/proc")
MODEL_PATH = Path(r"D:\2026\agentic_fleetops_copilot\models\champion_pdm_model.joblib")
FEATURE_COLS: List[str] = []


@lru_cache(maxsize=1)
def _extract_feature_cols_from_model() -> List[str]:
    """Extract feature column names from the champion XGBoost model.

    Returns the exact list of features the model was trained on.
    Falls back to empty list if model is unavailable.
    """
    if not MODEL_PATH.exists():
        return []

    try:
        model = joblib.load(MODEL_PATH)
        # XGBoost stores feature names in the booster
        if hasattr(model, 'get_booster'):
            booster = model.get_booster()
            if hasattr(booster, 'feature_names') and booster.feature_names:
                return list(booster.feature_names)
        # Fallback: check feature_names_in_ (sklearn convention)
        if hasattr(model, 'feature_names_in_'):
            return list(model.feature_names_in_)
    except Exception:
        pass

    return []

@lru_cache(maxsize=1)
def load_readouts() -> pd.DataFrame:
    """Load and cache operational readouts.

    Expected file (preferred): train_features.parquet (engineered features).
    Fallback: train_operational_readouts.csv (raw) — we will select a small
    set of columns to act as features.
    If nothing exists, return an empty dataframe and keep FEATURE_COLS empty.
    """
    global FEATURE_COLS

    # Try to extract features from model first
    model_features = _extract_feature_cols_from_model()
    if model_features:
        FEATURE_COLS = model_features

        # Load test data (simpler than train; use as live readouts)
    test_parquet = DATA_PATH / "test_features.parquet"
    parquet_path = DATA_PATH / "train_features.parquet"
    csv_path = Path(".data/component_x/data") / "train_operational_readouts.csv"

    if test_parquet.exists():
        df = pd.read_parquet(test_parquet)
        # If model features not extracted, use parquet columns as fallback
        if not FEATURE_COLS:
            FEATURE_COLS = [c for c in df.columns if c not in ("vehicle_id", "class_label", "time_step")]
        return df

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        if not FEATURE_COLS:
            FEATURE_COLS = [c for c in df.columns if c not in ("vehicle_id", "class_label", "time_step")]
        return df

    if csv_path.exists():
        usecols = ["vehicle_id", "time_step"]
        tmp = pd.read_csv(csv_path, nrows=5)
        numeric_cols = [c for c in tmp.columns if c not in usecols][:12]
        usecols.extend(numeric_cols)
        df = pd.read_csv(csv_path, usecols=usecols)
        if not FEATURE_COLS:
            FEATURE_COLS = numeric_cols
        return df

    # No data — return empty frame
    FEATURE_COLS = []
    return pd.DataFrame()


def get_vehicle_trajectory(component_x_vehicle_id: int) -> pd.DataFrame:
    """Return the time-ordered readouts for a single Component X vehicle.

    If no real data is available, returns an empty DataFrame.
    """
    df = load_readouts()
    if df.empty:
        return df
    traj = df[df["vehicle_id"] == component_x_vehicle_id].sort_values("time_step")
    return traj


def get_feature_vector(component_x_vehicle_id: int, time_step: int) -> dict:
    """Return a feature vector dict for the given vehicle and time_step.

    If the exact time_step isn't available, returns the last readout at or
    before the requested time_step. If no data exists, returns a small set of
    deterministic fallback features so the PdM model (or heuristic) can run.
    """
    df = load_readouts()
    if df.empty or not FEATURE_COLS:
        # deterministic fallbacks (stable pseudorandom-ish by vehicle id)
        base = int(component_x_vehicle_id or 1) % 10
        return {f"feat_{i}": float(((base + i) % 7) / 7.0) for i in range(12)}

    traj = get_vehicle_trajectory(component_x_vehicle_id)
    if traj.empty:
        # use the vehicle's mean row as fallback
        row = df[df["vehicle_id"] == df["vehicle_id"].iloc[0]].iloc[[-1]]
        return row[FEATURE_COLS].iloc[0].to_dict()

    row = traj[traj["time_step"] <= time_step]
    if row.empty:
        row = traj.iloc[[0]]
    else:
        row = row.iloc[[-1]]

    # Extract feature dict and pad missing columns with 0.0
    result = {}
    row_dict = row[FEATURE_COLS].iloc[0].to_dict()
    for col in FEATURE_COLS:
        result[col] = row_dict.get(col, 0.0)

    return result


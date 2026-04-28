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

DATA_PATH = Path(".data/component_x/proc")
FEATURE_COLS: List[str] = []


@lru_cache(maxsize=1)
def load_readouts() -> pd.DataFrame:
    """Load and cache operational readouts.

    Expected file (preferred): train_features.parquet (engineered features).
    Fallback: train_operational_readouts.csv (raw) — we will select a small
    set of columns to act as features.
    If nothing exists, return an empty dataframe and keep FEATURE_COLS empty.
    """
    global FEATURE_COLS
    # Prefer the processed test features (represents live/time-series snapshot)
    test_parquet = DATA_PATH / "test_features.parquet"
    parquet_path = DATA_PATH / "train_features.parquet"
    # legacy/raw path
    csv_path = Path(".data/component_x/data") / "train_operational_readouts.csv"

    if test_parquet.exists():
        df = pd.read_parquet(test_parquet)
        FEATURE_COLS = [c for c in df.columns if c not in ("vehicle_id", "class_label", "time_step")]
        return df

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path)
        FEATURE_COLS = [c for c in df.columns if c not in ("vehicle_id", "class_label", "time_step")]
        return df

    if csv_path.exists():
        # load only a subset of columns to keep memory reasonable
        usecols = ["vehicle_id", "time_step"]
        # pick up to 12 numeric columns heuristically
        tmp = pd.read_csv(csv_path, nrows=5)
        numeric_cols = [c for c in tmp.columns if c not in usecols][:12]
        usecols.extend(numeric_cols)
        df = pd.read_csv(csv_path, usecols=usecols)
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

    return row[FEATURE_COLS].iloc[0].to_dict()


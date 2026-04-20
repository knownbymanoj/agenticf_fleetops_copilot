# Design Spec: Polars-based Out-of-Core Feature Engineering Pipeline

- **Date**: 2026-04-12
- **Topic**: Scania Component X Feature Engineering
- **Status**: Implemented

## 1. Overview
The goal of this pipeline is to transform the 1.2GB `train_operational_readouts.csv` dataset into a feature-engineered table optimized for cost-sensitive predictive maintenance. Using the "Temporal-Multi-Snapshot" strategy, we will capture the evolving state of vehicles as they approach failure, mapping time-to-event into five urgency classes (0-4).

### The "Temporal-Multi-Snapshot" Strategy:

This approach captures the "degradation trajectory" of a vehicle, which is crucial for training a cost-sensitive model.
- **Process**: 
    1. Join readouts with `train_tte.csv` to compute `remaining_life` for every row.
    2. Map `remaining_life` to urgency classes (0: Safe, 1-3: Warning, 4: Imminent Failure).
    3. For each vehicle, extract the **latest readout for each unique class** it encountered.
- **Features**: 
    - The full sensor vector (105 cols) for each snapshot.
    - **Delta features**: The deviation from the vehicle's **chronological cumulative mean** for high-MI sensors.
    - **Temporal Target**: `class_label` (0-4) as the prediction objective.
- **Pros**: Increases training samples for rare failure classes (+40% data density), enables multi-class urgency detection.

### Leakage Prevention (Crucial Implementation Detail)
Because we are taking multiple snapshots from the same vehicle's history (e.g., at $t=100$ and $t=500$), we cannot use a global average of the vehicle's entire life. Doing so would leak future sensor patterns into early snapshots. 
**Solution**: Use a running (cumulative) average up to the specific time of the snapshot.

## 2. Architecture & Tools
- **Engine**: Polars (Lazy API) for out-of-core streaming.
- **Data Persistence**: Final feature matrix stored as `.parquet` for efficient downstream access.
- **Scalability**: Handles 1.1M+ rows using lazy evaluation and chunk-aware streaming.

## 3. Feature Set
### 3.1 Representative Snapshots (State)
- **Selection**: For each `vehicle_id`, extract the most recent row for each encountered `class_label`.
- **Columns**: All 105 numerical sensor columns.

### 3.2 Historical Deltas (Trend)
- **Calculation**: Deviation from the vehicle's **cumulative** mean:
  `delta = (snapshot_value - cumulative_mean) / (cumulative_mean + 1e-6)`
- **Logic**: Implemented in Polars using `(pl.col(c).cum_sum().over("id") / pl.int_range(1, count).over("id"))`.
- **Target Sensors**: Prefixes `167`, `272`, `459`, `158`, `309` (High MI).

### 3.3 Target Engineering (Multi-Class)
- **Logic**:
    - **Class 0**: Healthy trucks OR Failed trucks with `rem_life > 48`.
    - **Class 1**: Failure in 24-48 time steps.
    - **Class 2**: Failure in 12-24 time steps.
    - **Class 3**: Failure in 6-12 time steps.
    - **Class 4**: Imminent failure (0-6 time steps).

## 4. Pipeline Execution (Lazy Plan)
1. **Source**: `scan_csv` on `train_operational_readouts.csv`.
2. **Cumulative Means**: Compute running `mean` for all sensors per `vehicle_id` (Sorted by `time_step`).
3. **Temporal Tagging**: 
    - Join sensors with `train_tte.csv`.
    - Calculate `remaining_life` and assign `class_label` (0-4).
4. **Snapshot Extraction**: Group by `[vehicle_id, class_label]` and select `first()` (latest in each class).
5. **Delta Calculation**: Compute relative ratios for high-MI sensors based on their stored cumulative means.
6. **Finalization**: Join with `train_specifications.csv`, one-hot encode specs, and save to `.parquet`.

## 5. Success Criteria
- **Dimensionality**: ~31,000-35,000 total rows (significantly more than the 23,550 base vehicles).
- **Leakage Check**: `_mean` values for a snapshot at $T$ must only reference data from $[0, T]$.
- **Performance**: Execution completes within < 2 minutes on standard hardware.

## 6. Self-Review
- [x] **Placeholder scan**: No "TBD" or "TODO".
- [x] **Consistency**: Logic matches `02_feature_engineering.ipynb` implementation.
- [x] **Scope**: Focused on feature extraction, not model training.
- [x] **Ambiguity**: Clearly distinguishes between global and cumulative means.


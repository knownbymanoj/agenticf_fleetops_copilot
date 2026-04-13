# Design Spec: Polars-based Out-of-Core Feature Engineering Pipeline

- **Date**: 2026-04-12
- **Topic**: Scania Component X Feature Engineering
- **Status**: Draft

## 1. Overview
The goal of this pipeline is to transform the 1.2GB `train_operational_readouts.csv` dataset into a feature-engineered table optimized for predictive maintenance. Using the "Latest-Delta" Snapshot strategy, we will capture the most recent state of each vehicle and its deviation from historical norms.

### The "Latest-Delta" Snapshot:

This approach captures the "state" of the vehicle at the most recent readout, which is crucial for predicting imminent failure.
- Process: Scan the dataset once to identify the row with the maximum time_step for each vehicle_id.
- Features: 
    - The full sensor vector (105 cols) from that latest snapshot.
    - Delta features: The difference between the latest value and the average value for high-MI sensors (like 167_9).
    - Accumulation: max(time_step) representing total operating hours.
- Pros: Low memory footprint, high predictive power for failures.

 About the "Latest Snapshot" concept. It’s one of the most common and effective patterns in Predictive Maintenance (PdM).

1. What is happening? (The "What")
The Scania dataset is a Time Series. Each truck (vehicle_id) has multiple rows in the data, recorded at different time_step intervals (e.g., at 100 hours, 200 hours, 500 hours).
When we "select the row with the maximum time_step," we are essentially saying:
> "Find the very last message this truck sent before it either finished the study (Healthy) or broke down (Repair)."
Imagine a truck's life like a movie. We are taking a still frame of the very last second of that movie.
2. Why are we concentrating on this? (The "Why")
In predictive maintenance, the most recent sensor readings are usually the most "telling." 
*   Imminence: If a truck is about to fail, its sensors (like temperature, pressure, or vibration) usually show abnormal patterns right before the failure. Values from 2 years ago are less relevant than values from 2 hours ago.
*   State of Wear: The "Latest Snapshot" represents the current cumulative wear and tear. For example, a counter sensor like 171_0 (total distance) will be at its highest value in the latest snapshot.
*   Label Alignment: Our target variable (in_study_repair) tells us if the truck eventually failed. By looking at the latest data, we are looking at the sensor "signature" that led to that specific outcome.
3. The "Missing Piece" (Why we also need Deltas)
The latest snapshot alone isn't perfect. If a sensor value is "100," is that bad?
*   If it was "90" for the last month and just jumped to "100," that's a scary trend.
*   If it has been "100" for its whole life, that's just normal operation.
That is why our plan includes Deltas: 
> Delta = (Latest Value) - (Average of all previous values)
By combining the Latest Snapshot (where is it now?) with the Delta (how much did it just change?), we give the Copilot being built the best possible chance to "see" a breakdown coming.

## 2. Architecture & Tools
- **Engine**: Polars (Lazy API) for out-of-core streaming.
- **Data Persistence**: Final feature matrix stored as `.parquet` for efficient downstream access.
- **Scalability**: Handles 1.1M+ rows using lazy evaluation and chunk-aware streaming.

## 3. Feature Set
### 3.1 Latest Snapshot (State)
- **Selection**: For each `vehicle_id`, extract the row with `max(time_step)`.
- **Columns**: All 105 numerical sensor columns (`171_0`, `666_0`, etc.).

### 3.2 Historical Deltas (Trend)
- **Calculation**: For high-importance sensors identified in EDA, calculate:
  `delta = (latest_value - historical_mean) / (historical_mean + 1e-6)`
- **Target Sensors**: Prefixes `167`, `272`, `459`, `158`, `309` (based on MI scores).

### 3.3 Metadata & Labels
- **Vehicle Age**: `max(time_step)` as a feature (total operating hours).
- **Categorical Specs**: One-hot encode `Spec_0` to `Spec_7`.
- **Target**: `in_study_repair` (for training) and `class_label` (for multi-class mapping).

## 4. Pipeline Execution (Lazy Plan)
1. **Source**: `scan_csv` on `train_operational_readouts.csv`.
2. **Aggregations**:
   - `Group by vehicle_id` → compute `mean` for all sensors.
   - `Group by vehicle_id` → compute `max(time_step)` and extract corresponding values.
3. **Joins**:
   - Join `latest_row` with `mean_row`.
   - Calculate Delta features.
   - Join with `train_tte.csv` and `train_specifications.csv`.
4. **Finalization**: `collect(streaming=True)` and save to `train_features.parquet`.

## 5. Success Criteria
- **Dimensionality**: One row per `vehicle_id` (23,550 rows).
- **Data Quality**: Zero unexpected `nulls` in high-MI delta features.
- **Performance**: Execution completes within < 2 minutes on standard hardware.

## 6. Self-Review
- [x] **Placeholder scan**: No "TBD" or "TODO".
- [x] **Consistency**: Polars approach matches EDA findings.
- [x] **Scope**: Focused on feature extraction, not model training.
- [x] **Ambiguity**: Clearly defines "Latest Snapshot" and "Delta".

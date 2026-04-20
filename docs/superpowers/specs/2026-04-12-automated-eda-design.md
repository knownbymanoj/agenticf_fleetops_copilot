# Design Doc: Automated Sensor EDA for Scania Dataset

## 1. Goal
The objective is to improve Section 3.2 of `01_eda.ipynb` by replacing hardcoded numerical sensor lists with an automated feature selection and visualization process. This will help identify which of the 105+ sensors are most predictive of component failure urgency (`class_label` 0-4).

## 2. Approach

### 2.1 Automated Feature Ranking
- **Tool**: `sklearn.feature_selection.mutual_info_classif`.
- **Logic**:
    1. Identify all numerical columns excluding `vehicle_id` and metadata.
    2. Handle missing values (NaNs) using median imputation for the ranking step.
    3. Calculate Mutual Information (MI) scores against the target `in_study_repair`.
    4. Store and rank sensors by MI score.

### 2.2 Visualization Strategy
- **Ranking Plot**: Bar chart of the top 10 sensors with the highest MI scores.
- **Top Sensor Distributions**: KDE plots (2x2 grid) for the top 4 ranked sensors, segmented by failure status.
- **Histogram Heatmap**: 
    - Group histogram bins by prefix (e.g., `397_*`).
    - Calculate the normalized "Delta" (mean failure / mean healthy) for every bin.
    - Plot as a heatmap to show which histogram ranges are sensitive to failure.

## 3. Implementation Details
- **Dynamic Selection**: Use `df.select_dtypes(include='number')`.
- **Dependencies**: Add `from sklearn.feature_selection import mutual_info_classif` and `from sklearn.impute import SimpleImputer`.
- **Target Cell**: Replace hardcoded lists in Section 3.2 and add new analysis blocks.

## 4. Success Criteria
- Identifying the most informative sensors without manual list management.
- Visual evidence of distribution shifts in the top-ranked features.
- Heatmap clearly showing histogram "failure fingerprints".

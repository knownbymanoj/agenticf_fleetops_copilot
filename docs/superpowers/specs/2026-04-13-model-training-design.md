# Design Spec: Cost-Sensitive PdM Model Training (Phase 2C)

- **Date**: 2026-04-13
- **Topic**: Scania Component X Model Training & Experiment Tracking
- **Status**: Draft
- **Project**: `knownbymanoj/models-fleetops/fleetopscopilot` (W&B)

## 1. Overview
This phase implements the model training pipeline for predicting component failure (`class_label` 0-4). The objective is to minimize the "Total Cost" defined by the Scania IDA Challenge cost matrix, prioritizing the avoidance of False Negatives (missed repairs).

## 2. Evaluation Strategy: The Scania Cost Matrix
Success is measured by the lowest `Total_cost` on the test set.

### 2.1 The Matrix (Cost_n_m)
| Actual \ Predicted | 0 (Safe) | 1 | 2 | 3 | 4 (Repair) |
|---|---|---|---|---|---|
| **0 (Safe)** | 0 | 7 | 8 | 9 | 10 |
| **1** | 200 | 0 | 7 | 8 | 9 |
| **2** | 300 | 200 | 0 | 7 | 8 |
| **3** | 400 | 300 | 200 | 0 | 7 |
| **4 (Repair)** | 500 | 400 | 300 | 200 | 0 |

### 2.2 Metric Implementation
We will implement a custom `calculate_total_cost` function and integrate it as a custom evaluation metric (`feval`) for XGBoost and LightGBM.

## 3. Modeling Pipeline
We will experiment with multiple models and use Bayesian optimization to tune for the cost matrix.

### 3.1 Models
1. **Baseline**: Logistic Regression (Scikit-learn) with `class_weight='balanced'`.
2. **Model A**: Cost-Weighted **XGBoost**.
3. **Model B**: Cost-Weighted **LightGBM**.
4. **Ensemble**: A **VotingClassifier** (Soft Voting) combining the tuned XGBoost and LightGBM models.

### 3.2 Hyperparameter Tuning (Optuna)
- **Objective**: Minimize `calculate_total_cost` on a validation fold.
- **Search Space**: `learning_rate`, `max_depth`, `n_estimators`, `subsample`, `colsample_bytree`.
- **Integration**: Optuna's `WandbCallback` for tracking the study progress.

## 4. Experiment Tracking (W&B)
All runs will be logged to `fleetopscopilot` project.

- **Artifacts**: Save the best-performing models (.json or .joblib).
- **Plots**:
    - **Confusion Matrix**: Visualized as a heatmap of penalties ($Cost\_n\_m \times No\_instances$).
    - **Feature Importance**: SHAP values to explain "why" a truck was flagged for repair (crucial for Phase 4 Agent).
    - **Cost Reduction Curve**: Tracking the decrease in Total Cost across experiments.

## 5. Execution Plan (03_model_training.ipynb)
1. **Load Features**: Read `train_features.parquet` (generated in Phase 2B).
2. **Preprocessing**: Simple scaling (if needed for LR) and Label Encoding.
3. **Training Suite**: Run Baseline → Model A → Model B.
4. **Optimization**: Execute Optuna study for the top models.
5. **Final Evaluation**: Compare all models on the hold-out test set using the Cost Matrix.
6. **Persistence**: Export the champion model to `models/champion_pdm_model.joblib`.

## 6. Success Criteria
- **Cost Reduction**: Champion model `Total_cost` is significantly lower than the Logistic Regression baseline.
- **W&B Dashboard**: Complete set of metrics and plots available online.
- **SHAP Explanations**: High-MI sensors (167, 272, 459) should show clear influence in repair predictions.

## 7. Reasoning Log (Self-Review)
- **Cost vs Accuracy**: Standard Accuracy is ignored. A model with 80% accuracy but 0 missed Class 4 failures is superior to a model with 99% accuracy that misses even one Class 4 failure.
- **Sample Weights**: During training, we will assign higher weights to Class 4 samples to force the optimizer to focus on them.
- **Model Choice**: XGBoost and LightGBM are chosen for their speed, native support for multi-class, and ease of custom metric integration.

# Phase 2C: Cost-Sensitive PdM Model Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a predictive maintenance model that minimizes the Scania Component X cost matrix, using XGBoost/LightGBM with Optuna tuning and W&B logging.

**Architecture:** Load parquet features from Phase 2B, implement the Scania cost matrix as a custom metric, and train a suite of models (Baseline LR, XGBoost, LightGBM) optimized for this metric.

**Tech Stack:** `xgboost`, `lightgbm`, `scikit-learn`, `optuna`, `wandb`, `polars`, `pandas`, `joblib`.

---

### Task 1: Environment & Data Preparation

**Files:**
- Modify: `pyproject.toml` (if needed)
- Create: `notebooks/03_model_training.ipynb`

- [ ] **Step 1: Install missing dependencies**

Run: `pip install wandb optuna` (already in pyproject.toml but ensure environment is up-to-date)

- [ ] **Step 2: Initialize W&B and Load Data**

```python
import wandb
import polars as pl
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

# Initialize W&B
wandb.init(
    project="fleetopscopilot",
    entity="knownbymanoj", # updated to match user login
    name="data-loading-check"
)

# Load parquet
df = pl.read_parquet("../.data/component_x/proc/train_features.parquet").to_pandas()

# Define X and y
X = df.drop(columns=['vehicle_id', 'in_study_repair', 'class_label'])
y = df['class_label']

# Split 80/20 stratified
X_train, X_val, y_train, y_val = train_test_split(X, y, test_test_split=0.2, stratify=y, random_state=42)

wandb.log({"train_size": len(X_train), "val_size": len(X_val)})
```

- [ ] **Step 3: Commit**

```bash
git add notebooks/03_model_training.ipynb
git commit -m "chore: scaffold model training notebook and load data"
```

---

### Task 2: Custom Scania Cost Metric

**Files:**
- Modify: `notebooks/03_model_training.ipynb`

- [ ] **Step 1: Implement the cost matrix and evaluation function**

```python
from sklearn.metrics import confusion_matrix

scania_cost_matrix = np.array([
    [0,   7,   8,   9,  10],
    [200, 0,   7,   8,   9],
    [300, 200, 0,   7,   8],
    [400, 300, 200, 0,   7],
    [500, 400, 300, 200, 0]
])

def calculate_total_cost(y_true, y_pred):
    conf_matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3, 4])
    return np.sum(scania_cost_matrix * conf_matrix)

def scania_cost_feval(preds, dtrain):
    y_true = dtrain.get_label()
    y_pred = np.argmax(preds, axis=1)
    return 'scania_cost', calculate_total_cost(y_true, y_pred), False
```

- [ ] **Step 2: Commit**

```bash
git commit -m "feat: implement Scania cost matrix metric"
```

---

### Task 3: Baseline Logistic Regression

**Files:**
- Modify: `notebooks/03_model_training.ipynb`

- [ ] **Step 1: Train Baseline LR with balanced weights**

```python
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(class_weight='balanced', multi_class='multinomial', max_iter=1000))
])

pipeline.fit(X_train, y_train)
y_pred = pipeline.predict(X_val)

cost = calculate_total_cost(y_val, y_pred)
wandb.log({"baseline_total_cost": cost})
```

- [ ] **Step 2: Commit**

```bash
git commit -m "feat: add baseline Logistic Regression results"
```

---

### Task 4: Cost-Weighted XGBoost Training

**Files:**
- Modify: `notebooks/03_model_training.ipynb`

- [x] **Step 1: Prepare sample weights and train XGBoost**

```python
from xgboost import XGBClassifier
from wandb.integration.xgboost import WandbCallback

# Assign higher weights to failure cases (Class 4) to focus the optimizer
# According to the cost matrix, Cost_4_0 is 50x Cost_0_4 (roughly)
sample_weights = np.ones(len(y_train))
sample_weights[y_train == 4] = 50.0 

xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    objective='multi:softprob',
    num_class=5,
    callbacks=[WandbCallback()]
)

xgb.fit(
    X_train, y_train, 
    sample_weight=sample_weights,
    eval_set=[(X_val, y_val)],
    sample_weight_eval_set=[np.ones(len(y_val))] # use unweighted evaluation for metrics
)

y_pred_xgb = xgb.predict(X_val)
cost_xgb = calculate_total_cost(y_val, y_pred_xgb)
wandb.log({"xgb_total_cost": cost_xgb})
```

- [x] **Step 2: Commit**

```bash
git commit -m "feat: implement cost-weighted XGBoost"
```

---

### Task 5: Optuna Hyperparameter Optimization

**Files:**
- Modify: `notebooks/03_model_training.ipynb`

- [ ] **Step 1: Define and run Optuna study**

```python
import optuna

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
    }
    
    model = XGBClassifier(**params, objective='multi:softprob', num_class=5)
    model.fit(X_train, y_train, sample_weight=sample_weights)
    
    preds = model.predict(X_val)
    return calculate_total_cost(y_val, preds)

study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=20)

wandb.log({"best_cost": study.best_value, "best_params": study.best_params})
```

- [ ] **Step 2: Commit**

```bash
git commit -m "feat: add Optuna hyperparameter tuning"
```

---

### Task 6: Final Ensemble & Save Model

**Files:**
- Modify: `notebooks/03_model_training.ipynb`
- Create: `models/champion_pdm_model.joblib`

- [ ] **Step 1: Train final ensemble and save**

```python
import joblib
from sklearn.ensemble import VotingClassifier

# Train champion with best params
best_xgb = XGBClassifier(**study.best_params, objective='multi:softprob', num_class=5)
best_xgb.fit(X_train, y_train, sample_weight=sample_weights)

# Save to models/
joblib.dump(best_xgb, "../models/champion_pdm_model.joblib")
wandb.save("../models/champion_pdm_model.joblib")

# Log final confusion matrix
wandb.log({"conf_mat": wandb.plot.confusion_matrix(probs=None,
                        y_true=y_val, preds=best_xgb.predict(X_val),
                        class_names=["Safe", "Class1", "Class2", "Class3", "Repair"])})
```

- [ ] **Step 2: Final Commit**

```bash
git add models/champion_pdm_model.joblib
git commit -m "feat: save champion model and finalize Phase 2C"
```

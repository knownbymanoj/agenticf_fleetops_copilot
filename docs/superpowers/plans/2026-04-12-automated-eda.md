# Automated Sensor EDA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace hardcoded sensor lists in `01_eda.ipynb` with automated Mutual Information ranking and histogram shift visualizations.

**Architecture:** Use `sklearn` for statistical ranking and `seaborn` for visual comparison of healthy vs. failing vehicle distributions.

**Tech Stack:** `pandas`, `numpy`, `seaborn`, `matplotlib`, `scikit-learn`

---

### Task 1: Setup Imports and Dynamic Column Selection

**Files:**
- Modify: `notebooks/01_eda.ipynb`

- [ ] **Step 1: Add required imports to the first code cell or at the top of Section 3.2**

```python
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
```

- [ ] **Step 2: Dynamically identify numerical sensor columns**

```python
# In Section 3.2
all_numerical = df_merged.select_dtypes(include='number').columns.tolist()
# Exclude metadata and targets
exclude_cols = ['vehicle_id', 'time_step', 'in_study_repair', 'length_of_study_time_step']
sensor_cols = [c for c in all_numerical if c not in exclude_cols]
print(f"Total numerical sensors identified: {len(sensor_cols)}")
```

- [ ] **Step 3: Commit**

```bash
git commit -am "feat(eda): add dynamic sensor selection and imports"
```

### Task 2: Calculate Mutual Information Ranking

**Files:**
- Modify: `notebooks/01_eda.ipynb`

- [ ] **Step 1: Implement MI ranking logic**

```python
# Prepare data (handle NaNs for MI)
imputer = SimpleImputer(strategy='median')
X_imputed = imputer.fit_transform(df_merged[sensor_cols])
y = df_merged['in_study_repair']

# Calculate MI
mi_scores = mutual_info_classif(X_imputed, y, random_state=SEED)
mi_series = pd.Series(mi_scores, index=sensor_cols).sort_values(ascending=False)
```

- [ ] **Step 2: Visualize Top 10 Ranking**

```python
plt.figure(figsize=(10, 6))
mi_series.head(10).plot(kind='barh').invert_yaxis()
plt.title("Top 10 Sensors by Mutual Information with Failure")
plt.xlabel("Mutual Information Score")
plt.show()
```

- [ ] **Step 3: Commit**

```bash
git commit -am "feat(eda): implement and plot MI ranking for sensors"
```

### Task 3: Improve Feature Distributions (Top 4)

**Files:**
- Modify: `notebooks/01_eda.ipynb`

- [ ] **Step 1: Replace hardcoded `numerical_cols` with top 4 from MI**

```python
top_4_sensors = mi_series.head(4).index.tolist()

plt.figure(figsize=(14, 10))
for i, col in enumerate(top_4_sensors):
    plt.subplot(2, 2, i+1)
    sns.kdeplot(data=df_merged, x=col, hue="in_study_repair", fill=True, common_norm=False)
    plt.title(f"Distribution of {col} (MI Rank {i+1})")
plt.tight_layout()
plt.show()
```

- [ ] **Step 2: Commit**

```bash
git commit -am "feat(eda): plot KDE for top 4 automated sensors"
```

### Task 4: Histogram Failure Fingerprint (Heatmap)

**Files:**
- Modify: `notebooks/01_eda.ipynb`

- [ ] **Step 1: Calculate Delta (Shift) for all bins**

```python
# Group by prefix
prefixes = sorted(list(set([c.split('_')[0] for c in sensor_cols if '_' in c])))
delta_data = []

for p in prefixes:
    bins = [c for c in sensor_cols if c.startswith(p + '_')]
    # Calculate mean for healthy (0) and repair (1)
    means = df_merged.groupby('in_study_repair')[bins].mean()
    # Shift = (Mean_Repair / Mean_Healthy) - 1
    # Add small epsilon to avoid div by zero
    delta = (means.loc[1] / (means.loc[0] + 1e-6)) - 1
    delta.index = [int(i.split('_')[1]) for i in delta.index] # Get bin index
    delta.name = p
    delta_data.append(delta)

df_delta = pd.concat(delta_data, axis=1).T.sort_index(axis=1)
```

- [ ] **Step 2: Plot Heatmap**

```python
plt.figure(figsize=(15, 8))
sns.heatmap(df_delta, cmap='RdBu_r', center=0, annot=False)
plt.title("Histogram Bin Shifts (Repair vs Healthy Delta)")
plt.xlabel("Bin Index")
plt.ylabel("Sensor Prefix")
plt.show()
```

- [ ] **Step 3: Commit**

```bash
git commit -am "feat(eda): add histogram shift heatmap"
```

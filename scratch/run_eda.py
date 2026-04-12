import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Settings
sns.set_theme(style="whitegrid")
DATA_DIR = ".data/component_x/data/"
SEED = 42
SAMPLE_PCT = 0.1
np.random.seed(SEED)

print(f"Data directory: {DATA_DIR}")

# Load TTE and Specs
df_tte = pd.read_csv(os.path.join(DATA_DIR, "train_tte.csv"))
df_specs = pd.read_csv(os.path.join(DATA_DIR, "test_specifications.csv")) # Oh wait, why did it say test_specifications in the plan? Ah, train_specifications.csv exists too.

train_specs_path = os.path.join(DATA_DIR, "train_specifications.csv")
df_specs = pd.read_csv(train_specs_path)

print(f"TTE shape: {df_tte.shape}")
print(f"Specs shape: {df_specs.shape}")

# Load 10% sample of operational readouts
train_readouts_path = os.path.join(DATA_DIR, "train_operational_readouts.csv")

# Use a faster way to sample: random choice of indices
# First, get the number of lines
print("Counting lines in train_operational_readouts.csv...")
with open(train_readouts_path, 'r') as f:
    n_rows = sum(1 for line in f) - 1

sample_size = int(n_rows * SAMPLE_PCT)
skip_indices = np.random.choice(range(1, n_rows + 1), n_rows - sample_size, replace=False)
skip_indices.sort()

print(f"Sampling {sample_size} rows out of {n_rows}...")
df_readouts = pd.read_csv(train_readouts_path, skiprows=skip_indices)
print(f"Sampled Readouts shape: {df_readouts.shape}")

# Merge
df_merged = df_readouts.merge(df_tte, on="vehicle_id", how="left")
df_merged = df_merged.merge(df_specs, on="vehicle_id", how="left")

print(f"Merged shape: {df_merged.shape}")

# Inspect Class Imbalance
fail_rate = df_tte['in_study_repair'].mean() * 100
print(f"Overall vehicle failure rate: {fail_rate:.2f}%")

# Inspect readouts distribution
print("\nNumerical sensor summary:")
# Identify 8 numerical counters (single bins) and 6 histograms
all_sensor_cols = [c for c in df_readouts.columns if c not in ['vehicle_id', 'time_step']]
numerical_cols = ['171_0', '666_0', '427_0', '837_0', '309_0', '835_0', '370_0', '100_0']
hist_prefixes = ['167', '272', '291', '158', '459', '397']

print(df_merged[numerical_cols].describe().loc[['mean', 'std', 'min', 'max']])

# Histogram check
print(f"\nFound {len(hist_prefixes)} histograms.")
for prefix in hist_prefixes:
    bins = [c for c in all_sensor_cols if c.startswith(prefix + '_')]
    print(f"Histogram {prefix} has {len(bins)} bins.")

# Check for missing values
missing = df_merged.isnull().sum().sum()
print(f"Total missing values in merged sample: {missing}")

# Check for labels in validation_labels to confirm class logic
val_labels_path = os.path.join(DATA_DIR, "validation_labels.csv")
df_val_labels = pd.read_csv(val_labels_path)
print("\nValidation label distribution (Multi-class):")
print(df_val_labels['label'].value_counts().sort_index())

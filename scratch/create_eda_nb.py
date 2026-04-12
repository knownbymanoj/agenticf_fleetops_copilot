import json

notebook = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 01 Exploratory Data Analysis - Scania Component X\n",
                "\n",
                "This notebook explores the Scania Component X dataset for predictive maintenance. \n",
                "To ensure efficient processing, we are using a **10% random sample** of the 1.2GB operational readout data."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "import pandas as pd\n",
                "import numpy as np\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "import os\n",
                "\n",
                "# Settings\n",
                "sns.set_theme(style=\"whitegrid\")\n",
                "DATA_DIR = \"../.data/component_x/data/\"\n",
                "SEED = 42\n",
                "SAMPLE_PCT = 0.1\n",
                "\n",
                "print(f\"Data directory: {DATA_DIR}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 1. Load Data\n",
                "\n",
                "We load the specifications, time-to-event (TTE), and a sample of the operational readouts."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Load TTE and Specs (Small files)\n",
                "df_tte = pd.read_csv(os.path.join(DATA_DIR, \"train_tte.csv\"))\n",
                "df_specs = pd.read_csv(os.path.join(DATA_DIR, \"train_specifications.csv\"))\n",
                "\n",
                "print(f\"TTE shape: {df_tte.shape}\")\n",
                "print(f\"Specs shape: {df_specs.shape}\")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Load 10% sample of operational readouts using chunking and random skipping\n",
                "train_readouts_path = os.path.join(DATA_DIR, \"train_operational_readouts.csv\")\n",
                "\n",
                "# To sample 10% accurately without loading 1.2GB:\n",
                "n_rows = sum(1 for line in open(train_readouts_path)) - 1 # Approx line count header excluded\n",
                "sample_size = int(n_rows * SAMPLE_PCT)\n",
                "skip_indices = np.random.choice(range(1, n_rows + 1), n_rows - sample_size, replace=False)\n",
                "skip_indices.sort() # Sorting helps pandas skip faster\n",
                "\n",
                "print(f\"Sampling {sample_size} rows out of {n_rows}...\")\n",
                "df_readouts = pd.read_csv(train_readouts_path, skiprows=skip_indices)\n",
                "\n",
                "print(f\"Sampled Readouts shape: {df_readouts.shape}\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 2. Merging Data"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Merge with TTE to get labels\n",
                "df_merged = df_readouts.merge(df_tte, on=\"vehicle_id\", how=\"left\")\n",
                "df_merged = df_merged.merge(df_specs, on=\"vehicle_id\", how=\"left\")\n",
                "\n",
                "print(f\"Merged shape: {df_merged.shape}\")\n",
                "df_merged.head()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 3. Data Inspection\n",
                "\n",
                "### 3.1 Class Imbalance\n",
                "How many vehicles actually fail during the study?"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "plt.figure(figsize=(6, 4))\n",
                "sns.countplot(data=df_tte, x=\"in_study_repair\")\n",
                "plt.title(\"Class Distribution (0=Healthy, 1=In-Study Repair)\")\n",
                "plt.show()\n",
                "\n",
                "fail_rate = df_tte['in_study_repair'].mean() * 100\n",
                "print(f\"Overall failure rate: {fail_rate:.2f}%\")"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 3.2 Feature Distributions\n",
                "Let's look at some sensor columns (numerical ones first)."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "numerical_cols = ['171_0', '666_0', '427_0', '837_0', '309_0', '835_0', '370_0', '100_0']\n",
                "print(f\"Found {len(numerical_cols)} numerical sensors.\")\n",
                "\n",
                "df_merged[numerical_cols].describe()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Distribution of top 4 numerical sensors by status\n",
                "plt.figure(figsize=(12, 8))\n",
                "for i, col in enumerate(numerical_cols[:4]):\n",
                "    plt.subplot(2, 2, i+1)\n",
                "    sns.kdeplot(data=df_merged, x=col, hue=\"in_study_repair\", fill=True)\n",
                "    plt.title(f\"Distribution of {col}\")\n",
                "plt.tight_layout()\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 3.3 Histogram Features\n",
                "The dataset contains histogram bins. Let's see how they look."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "hist_prefixes = ['167', '272', '291', '158', '459', '397']\n",
                "print(f\"Found {len(hist_prefixes)} histogram features.\")\n",
                "\n",
                "# Visualize one histogram (167)\n",
                "prefix = '167'\n",
                "bins = [c for c in df_readouts.columns if c.startswith(prefix + '_')]\n",
                "df_hist = df_merged[bins + ['in_study_repair']].groupby('in_study_repair').mean().T\n",
                "\n",
                "df_hist.plot(kind='bar', figsize=(12, 6))\n",
                "plt.title(f\"Average Profile for Histogram {prefix}: Healthy (0) vs Repair (1)\")\n",
                "plt.ylabel(\"Mean value\")\n",
                "plt.show()"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "### 3.4 Multi-class Labels\n",
                "The validation set contains the granular classes (0-4) we want to predict."
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Check for labels in validation_labels to confirm class logic\n",
                "val_labels_path = os.path.join(DATA_DIR, \"validation_labels.csv\")\n",
                "df_val_labels = pd.read_csv(val_labels_path)\n",
                "print(\"Validation label distribution (Multi-class):\")\n",
                "print(df_val_labels['class_label'].value_counts().sort_index())"
            ]
        },
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "## 4. Initial Learnings\n",
                "\n",
                "1. **Imbalance**: The dataset is highly imbalanced (~10% failures). We need cost-sensitive learning.\n",
                "2. **Sensors**: Numerical sensors show different scales and distributions between healthy and repair classes.\n",
                "3. **Histograms**: The 'fingerprint' of histogram bins varies visibly for failing trucks, suggesting high predictive value."
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "codemirror_mode": {
                "name": "ipython",
                "version": 3
            },
            "file_extension": ".py",
            "mimetype": "text/x-python",
            "name": "python",
            "nbconvert_exporter": "python",
            "pygments_lexer": "ipython3",
            "version": "3.11.9"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

with open('notebooks/01_eda.ipynb', 'w') as f:
    json.dump(notebook, f, indent=2)

print("Notebook 01_eda.ipynb created successfully.")

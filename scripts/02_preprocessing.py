#!/usr/bin/env python
# coding: utf-8

# # 02 — Preprocessing and Temporal Splits
# 
# This notebook constructs the official temporal groups and applies training-only preprocessing. It samples 10,000 normal training observations per year for a reproducible, CPU-friendly run. Evaluation uses a stratified 10,000-row sample per test year.

# In[1]:


from pathlib import Path
import sys, json, time, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.cwd()))
from src.research_pipeline import *
warnings.filterwarnings("ignore")
DATA_DIR = find_data_dir()
print("Project:", Path.cwd())
print("Dataset:", DATA_DIR)


# In[2]:


X_train_raw, train_audit = load_training(DATA_DIR, n_per_year=10000, seed=42)
tests, test_audit = load_tests(DATA_DIR, n_per_year=10000, seed=1000)
display(train_audit)
display(test_audit)
print("Raw training matrix:",X_train_raw.shape)
print("Training labels are normal-only by design.")


# In[3]:


preprocessor=make_preprocessor()
t0=time.perf_counter()
X_train=preprocessor.fit_transform(X_train_raw).astype(np.float32)
prep_seconds=time.perf_counter()-t0
transformed={}
for year,pack in tests.items():
    transformed[year]=preprocessor.transform(pack["X_raw"]).astype(np.float32)
print("Transformed training shape:",X_train.shape)
print("Transformed test shapes:",{y:x.shape for y,x in transformed.items()})
print("Preprocessing fit seconds:",round(prep_seconds,4))
print("Categorical fields one-hot encoded:",CAT_COLS)
print("Numeric fields robust-scaled:",NUM_COLS)


# In[4]:


# Verify that the fitted transformer has learned categories from training data only.
ohe=preprocessor.named_transformers_["categorical"]
print("One-hot feature count:",len(ohe.get_feature_names_out(CAT_COLS)))
print("Total transformed features:",X_train.shape[1])
print("Any non-finite training values:",bool((~np.isfinite(X_train)).any()))


# ## Leakage controls
# 
# - The model input is limited to the 14 conventional features in columns 0–13.
# - Timestamp (column 14), auxiliary columns (15–17), label (18), and protocol (19) are excluded from this feature matrix.
# - Categorical vocabularies and numeric scaling are fitted on normal training observations only.
# - Unknown test categories are ignored by the fitted one-hot encoder.
# - Test labels are retained only for evaluation.

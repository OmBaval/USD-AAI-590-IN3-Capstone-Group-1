#!/usr/bin/env python
# coding: utf-8

# # 03 — Distribution Shift Analysis
# 
# This notebook compares feature distributions in normal training observations against each yearly IID, NEAR and FAR test sample. Population Stability Index (PSI) is a descriptive marginal-shift diagnostic, not proof of concept drift.

# In[1]:


from pathlib import Path
import sys, time, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path.cwd()))
from src.research_pipeline import *
warnings.filterwarnings("ignore")
DATA_DIR=find_data_dir()
print("Dataset directory:",DATA_DIR)


# In[2]:


X_train_raw, train_audit = load_training(DATA_DIR,n_per_year=10000,seed=42)
tests, test_audit = load_tests(DATA_DIR,n_per_year=10000,seed=1000)
display(train_audit)
display(test_audit)


# In[3]:


rows=[]
for year,pack in tests.items():
    current=pack["X_raw"]
    for col in NUM_COLS:
        rows.append({"year":year,"split":pack["split"],"feature":col,
                     "type":"numeric","psi":psi_numeric(X_train_raw[col],current[col])})
    for col in CAT_COLS:
        rows.append({"year":year,"split":pack["split"],"feature":col,
                     "type":"categorical","psi":psi_categorical(X_train_raw[col],current[col])})
psi_df=pd.DataFrame(rows)
display(psi_df.groupby(["split","type"])["psi"].agg(["mean","median","max"]).round(4))
psi_df.to_csv("results/feature_shift_psi_by_year.csv",index=False)


# In[4]:


plot_df=psi_df.groupby(["split","type"],as_index=False)["psi"].mean()
pivot=plot_df.pivot(index="split",columns="type",values="psi").reindex(["IID","NEAR","FAR"])
ax=pivot.plot(kind="bar",figsize=(8,4))
ax.set_ylabel("Mean PSI"); ax.set_title("Feature distribution shift by temporal split")
plt.xticks(rotation=0); plt.tight_layout()
plt.savefig("plots/feature_shift_psi.png",dpi=160); plt.show()


# ## Interpretation
# 
# Higher PSI indicates larger marginal distribution change under the selected binning. Compare IID, NEAR and FAR patterns with the detector results in Notebook 05. PSI does not capture all multivariate changes and should not be interpreted as a causal explanation.

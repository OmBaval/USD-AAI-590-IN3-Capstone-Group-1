#!/usr/bin/env python
# coding: utf-8

# # 01 — AnoShift Dataset Exploration
# 
# This executed notebook audits the uploaded AnoShift subset files, their yearly row counts, label distributions, and the 14 benchmark features. The label mapping is `1 = normal/inlier`, `-1/-2 = anomaly/outlier`.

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


from collections import Counter
inventory=[]
for p in sorted(DATA_DIR.glob("*_subset*.csv.gz")):
    n=0; counts=Counter()
    for chunk in pd.read_csv(p, compression="gzip", usecols=["18"], chunksize=100000):
        n += len(chunk)
        counts.update(chunk["18"].value_counts().to_dict())
    inventory.append({"file":p.name,"rows":n,"normal_1":counts.get(1,0),
                      "known_anomaly_-1":counts.get(-1,0),
                      "unknown_anomaly_-2":counts.get(-2,0),
                      "compressed_MB":round(p.stat().st_size/1024**2,2)})
inventory_df=pd.DataFrame(inventory)
display(inventory_df)
print("Total uploaded subset files:",len(inventory_df))
print("Total records across all 20 files:",f"{inventory_df.rows.sum():,}")
inventory_df.to_csv("results/dataset_inventory.csv",index=False)


# In[3]:


sample = pd.read_csv(DATA_DIR/"2010_subset.csv.gz", compression="gzip", nrows=1000)
display(sample.head())
schema = pd.DataFrame({"column":sample.columns,"dtype":sample.dtypes.astype(str).values,
                       "unique_in_first_1000":[sample[c].nunique(dropna=False) for c in sample.columns]})
display(schema)


# In[4]:


label_counts = inventory_df[["normal_1","known_anomaly_-1","unknown_anomaly_-2"]].sum()
ax=label_counts.plot(kind="bar",figsize=(7,4),title="Label counts across uploaded files")
ax.set_ylabel("Rows"); plt.xticks(rotation=0); plt.tight_layout(); plt.show()


# ## Data interpretation
# 
# The primary AnoShift OOD protocol uses 5 training files (2006–2010), 5 IID validation files (2006–2010), 3 NEAR test files (2011–2013), and 2 FAR test files (2014–2015). The additional validation files for 2011–2015 are retained in the upload inventory but are not part of the primary OOD test protocol.

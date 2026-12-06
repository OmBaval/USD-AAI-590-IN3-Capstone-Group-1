#!/usr/bin/env python
# coding: utf-8

# # 06 — Comparative Analysis and Research Findings
# 
# This notebook derives the comparative summary from the executed per-year metrics. Conclusions are limited to this one-seed, 10,000-row-per-year sample run.

# In[1]:


from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt
metrics=pd.read_csv("results/metrics_by_year_seed.csv")
summary=pd.read_csv("results/metrics_summary.csv")
display(summary.round(4))


# In[2]:


roc=summary.pivot(index="model",columns="split",values="roc_auc_mean").reindex(columns=["IID","NEAR","FAR"])
display(roc.round(4))
for split in ["NEAR","FAR"]:
    print("ROC-AUC delta from IID to",split)
    display((roc[split]-roc["IID"]).rename("delta_ROC_AUC").to_frame().round(4))


# In[3]:


print("IID ranking by ROC-AUC")
display(summary[summary.split=="IID"].sort_values("roc_auc_mean",ascending=False)[["model","roc_auc_mean","pr_auc_mean","f1_mean"]])
print("IID ranking by inference latency (lower is faster)")
display(summary[summary.split=="IID"].sort_values("inference_ms_per_row_mean")[["model","inference_ms_per_row_mean","throughput_rows_per_second_mean"]])


# In[4]:


fig,ax=plt.subplots(figsize=(8,4))
roc.plot(kind="bar",ax=ax)
ax.set_title("Mean ROC-AUC by detector and AnoShift split")
ax.set_ylabel("ROC-AUC"); ax.tick_params(axis="x",rotation=25)
plt.tight_layout(); plt.savefig("plots/final_roc_auc_comparison.png",dpi=160); plt.show()
summary.to_csv("results/final_comparative_summary.csv",index=False)


# ## Findings to discuss in the capstone
# 
# Use the displayed tables to discuss:
# 1. Which model ranks anomalies best under IID, NEAR and FAR conditions.
# 2. Whether the ranking changes as temporal distance increases.
# 3. How PR-AUC differs from ROC-AUC under the benchmark's changing anomaly prevalence.
# 4. Whether the fastest detector also offers acceptable detection quality.
# 5. Limitations of one-seed sampling, the fixed threshold, the 10,000-row yearly test samples, and the numeric/categorical feature representation.
# 
# Do not claim general superiority from this pilot run. Expand the sample and repeat seeds before final submission.

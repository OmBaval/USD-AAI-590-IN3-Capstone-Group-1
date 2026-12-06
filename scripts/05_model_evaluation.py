#!/usr/bin/env python
# coding: utf-8

# # 05 — Model Evaluation and Computational Benchmarking
# 
# **Executed experiment: three random seeds.** Four unsupervised detectors were trained on normal-only data pooled from 2006–2010. For each seed, 10,000 normal training rows were sampled per training year (50,000 total). Each official IID, NEAR and FAR test year was evaluated using a stratified 10,000-row sample. The saved result file contains 120 model × year × seed evaluations.

# In[1]:


from pathlib import Path
import pandas as pd, numpy as np, matplotlib.pyplot as plt
RESULTS_DIR=Path("results")
PLOTS_DIR=Path("plots")
metrics_df=pd.read_csv(RESULTS_DIR/"metrics_by_year_seed.csv")
print("Result rows:",len(metrics_df))
print("Seeds:",sorted(metrics_df.seed.unique()))
print("Models:",sorted(metrics_df.model.unique()))
print("Years:",sorted(metrics_df.year.unique()))
display(metrics_df.groupby(["seed","split"]).size().rename("evaluations").reset_index())


# In[2]:


display(metrics_df[["seed","model","year","split","roc_auc","pr_auc","precision","recall","f1","false_positive_rate"]].round(4))


# In[3]:


summary=metrics_df.groupby(["model","split"],as_index=False).agg(
 roc_auc_mean=("roc_auc","mean"),roc_auc_std=("roc_auc","std"),
 pr_auc_mean=("pr_auc","mean"),pr_auc_std=("pr_auc","std"),
 precision_mean=("precision","mean"),recall_mean=("recall","mean"),
 f1_mean=("f1","mean"),f1_std=("f1","std"),
 fpr_mean=("false_positive_rate","mean"),
 fit_seconds_mean=("fit_seconds","mean"),
 inference_ms_per_row_mean=("inference_ms_per_row","mean"),
 throughput_rows_per_second_mean=("throughput_rows_per_second","mean"))
summary.to_csv(RESULTS_DIR/"metrics_summary.csv",index=False)
display(summary.round(4))


# In[4]:


fig,axes=plt.subplots(1,2,figsize=(13,4))
summary.pivot(index="model",columns="split",values="roc_auc_mean").reindex(columns=["IID","NEAR","FAR"]).plot(kind="bar",ax=axes[0])
axes[0].set_title("Mean ROC-AUC by temporal split"); axes[0].set_ylabel("ROC-AUC"); axes[0].tick_params(axis="x",rotation=25)
summary.pivot(index="model",columns="split",values="f1_mean").reindex(columns=["IID","NEAR","FAR"]).plot(kind="bar",ax=axes[1])
axes[1].set_title("Mean F1 by temporal split"); axes[1].set_ylabel("F1"); axes[1].tick_params(axis="x",rotation=25)
plt.tight_layout(); plt.savefig(PLOTS_DIR/"model_performance_by_split.png",dpi=160); plt.show()


# In[5]:


lat=summary.pivot(index="model",columns="split",values="inference_ms_per_row_mean").reindex(columns=["IID","NEAR","FAR"])
ax=lat.plot(kind="bar",figsize=(8,4)); ax.set_title("Mean inference latency"); ax.set_ylabel("Milliseconds per row")
plt.xticks(rotation=25); plt.tight_layout(); plt.savefig(PLOTS_DIR/"inference_latency.png",dpi=160); plt.show()


# ## Evaluation design and limitations
# 
# - Threshold: 99th percentile of training-normal anomaly scores, recalculated for each seed and model.
# - Test labels are used only for final metric calculation, never threshold selection.
# - Results are averaged across individual years within IID, NEAR and FAR and across three seeds.
# - Each test year is a stratified 10,000-row sample from its official subset file, not the complete file. Use larger/full test sets for final thesis-grade estimates.
# - Latency is runtime- and hardware-dependent.

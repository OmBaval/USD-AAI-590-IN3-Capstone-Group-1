#!/usr/bin/env python
# coding: utf-8

# # 04 — Lightweight Model Implementation
# 
# This notebook fits five unsupervised anomaly detectors using normal training data only and inspects their score distributions on a held-out IID sample.

# In[1]:


from pathlib import Path
import sys, time, warnings
import numpy as np, pandas as pd
sys.path.insert(0,str(Path.cwd()))
sys.path.insert(0,str(Path.cwd().parent))
from src.research_pipeline import *
warnings.filterwarnings("ignore")
DATA_DIR=find_data_dir()


# In[2]:


X_train_raw, train_audit=load_training(DATA_DIR,n_per_year=10000,seed=42)
tests,test_audit=load_tests(DATA_DIR,n_per_year=10000,seed=1000)
preprocessor=make_preprocessor()
X_train=preprocessor.fit_transform(X_train_raw).astype(np.float32)
X_iid=preprocessor.transform(tests[2006]["X_raw"]).astype(np.float32)
print("Training matrix:",X_train.shape,"IID sample:",X_iid.shape)


# In[3]:


model_rows=[]
fitted_models={}
for name,model in build_models(seed=42).items():
    t0=time.perf_counter(); model.fit(X_train); fit_s=time.perf_counter()-t0
    scores=model.score_samples(X_iid)
    fitted_models[name]=model
    model_rows.append({"model":name,"fit_seconds":fit_s,
       "score_min":float(scores.min()),"score_median":float(np.median(scores)),
       "score_max":float(scores.max()),"finite_scores":bool(np.isfinite(scores).all())})
display(pd.DataFrame(model_rows))


# In[4]:


thresholds=[]
for name,model in fitted_models.items():
    calibration = (model.calibration_scores_ if name=="TorchAutoencoder"
                   else model.score_samples(X_train))
    thresholds.append({"model":name,"training_normal_q99":float(np.quantile(calibration,.99)),
                       "calibration_score_mean":float(calibration.mean()),
                       "calibration_score_std":float(calibration.std())})
display(pd.DataFrame(thresholds))


# ## Model definitions
# 
# - **Robust Z-Score:** maximum absolute deviation scaled by median absolute deviation.
# - **Isolation Forest:** isolation-based anomaly score; sign is reversed so larger scores indicate more anomalous observations.
# - **HBOS:** sum of negative log histogram densities across features.
# - **PCA reconstruction:** mean squared reconstruction error using 20 principal components.
# 
# Hyperparameters are baseline settings and are not tuned on test labels.
# 
# - **PyTorch autoencoder:** fully connected 312–128–32–128–312 network trained on normal traffic with Adam and mean-squared reconstruction loss. A held-out normal validation partition supports early stopping and threshold calibration.

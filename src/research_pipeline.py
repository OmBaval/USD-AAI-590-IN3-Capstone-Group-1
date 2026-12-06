from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.metrics import (roc_auc_score, average_precision_score,
    precision_score, recall_score, f1_score, confusion_matrix)

CAT_COLS = ["0", "1", "2", "3", "13"]
NUM_COLS = [str(i) for i in range(4, 13)]
FEATURE_COLS = CAT_COLS + NUM_COLS
LABEL_COL = "18"

def find_data_dir():
    candidates = [Path("/mnt/data"), Path("data"), Path("../data")]
    for p in candidates:
        if (p / "2006_subset.csv.gz").exists():
            return p.resolve()
    raise FileNotFoundError("Place the 20 AnoShift CSV.GZ files in a folder named data/.")

def load_file(path):
    df = pd.read_csv(path, compression="gzip", usecols=FEATURE_COLS+[LABEL_COL], low_memory=False)
    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce")
    df = df[df[LABEL_COL].isin([1, -1, -2])].copy()
    df["y"] = (df[LABEL_COL] != 1).astype("int8")
    return df

def sample_year(path, n=10000, seed=42, normal_only=False):
    df = load_file(path)
    if normal_only:
        df = df[df["y"] == 0]
        take = min(n, len(df))
        df = df.sample(n=take, random_state=seed)
    elif len(df) > n:
        _, keep = train_test_split(np.arange(len(df)), test_size=n,
                                   random_state=seed, stratify=df["y"])
        df = df.iloc[keep]
    return df.reset_index(drop=True)

def load_training(data_dir=None, n_per_year=10000, seed=42):
    data_dir = Path(data_dir) if data_dir else find_data_dir()
    parts, audit = [], []
    for year in range(2006, 2011):
        path = data_dir / f"{year}_subset.csv.gz"
        df = load_file(path)
        normal = df[df["y"] == 0]
        chosen = normal.sample(n=min(n_per_year, len(normal)), random_state=seed)
        parts.append(chosen[FEATURE_COLS])
        audit.append({"year": year, "source_rows": len(df),
                      "available_normal": len(normal), "normal_sampled": len(chosen)})
    return pd.concat(parts, ignore_index=True), pd.DataFrame(audit)

def load_tests(data_dir=None, n_per_year=10000, seed=1000):
    data_dir = Path(data_dir) if data_dir else find_data_dir()
    specs = []
    for year in range(2006, 2011):
        specs.append((year, "IID", f"{year}_subset_valid.csv.gz"))
    for year in range(2011, 2014):
        specs.append((year, "NEAR", f"{year}_subset.csv.gz"))
    for year in range(2014, 2016):
        specs.append((year, "FAR", f"{year}_subset.csv.gz"))
    tests, audit = {}, []
    for year, split, filename in specs:
        df = sample_year(data_dir/filename, n=n_per_year, seed=seed+year)
        tests[year] = {"split": split, "X_raw": df[FEATURE_COLS].copy(),
                       "y": df["y"].to_numpy()}
        audit.append({"year":year,"split":split,"file":filename,
                      "sample_rows":len(df),"normal":int((df["y"]==0).sum()),
                      "anomaly":int((df["y"]==1).sum())})
    return tests, pd.DataFrame(audit)

def make_preprocessor():
    return ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore",
          sparse_output=False, dtype=np.float32), CAT_COLS),
        ("numeric", RobustScaler(), NUM_COLS)
    ], remainder="drop", sparse_threshold=0.0)

class RobustZScore:
    def fit(self, X):
        self.median_ = np.median(X, axis=0)
        mad = np.median(np.abs(X-self.median_), axis=0)
        self.scale_ = np.where(mad > 1e-8, 1.4826*mad, 1.0)
        return self
    def score_samples(self, X):
        return np.max(np.abs((X-self.median_)/self.scale_), axis=1)

class HBOS:
    def __init__(self, bins=10): self.bins = bins
    def fit(self, X):
        self.edges_, self.densities_ = [], []
        n = len(X)
        for j in range(X.shape[1]):
            col = X[:, j]
            edges = np.unique(np.quantile(col, np.linspace(0,1,self.bins+1)))
            if len(edges) < 2:
                edges = np.array([col.min()-1e-6, col.max()+1e-6])
            counts, edges = np.histogram(col, bins=edges)
            widths = np.maximum(np.diff(edges), 1e-12)
            density = (counts+1e-6)/(n+1e-6*len(counts))/widths
            self.edges_.append(edges); self.densities_.append(density)
        return self
    def score_samples(self, X):
        score = np.zeros(len(X), dtype=np.float64)
        for j, (edges, density) in enumerate(zip(self.edges_, self.densities_)):
            idx = np.searchsorted(edges, X[:,j], side="right")-1
            idx = np.clip(idx, 0, len(density)-1)
            score += -np.log(np.maximum(density[idx], 1e-12))
        return score

class PCAReconstruction:
    def __init__(self, n_components=20, random_state=42):
        self.n_components=n_components; self.random_state=random_state
    def fit(self, X):
        self.pca_ = PCA(n_components=min(self.n_components, X.shape[1]),
                        svd_solver="randomized", random_state=self.random_state)
        self.pca_.fit(X)
        return self
    def score_samples(self, X):
        Z = self.pca_.transform(X)
        reconstruction = self.pca_.inverse_transform(Z)
        return np.mean((X-reconstruction)**2, axis=1)

def build_models(seed=42):
    return {
        "RobustZScore": RobustZScore(),
        "IsolationForest": IsolationForest(n_estimators=100, max_samples=256,
             contamination="auto", random_state=seed, n_jobs=-1),
        "HBOS": HBOS(bins=10),
        "PCAReconstruction": PCAReconstruction(n_components=20, random_state=seed)
    }

def evaluate_scores(y, scores, threshold):
    pred = (scores > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return {
        "roc_auc": roc_auc_score(y, scores) if len(np.unique(y)) > 1 else np.nan,
        "pr_auc": average_precision_score(y, scores) if len(np.unique(y)) > 1 else np.nan,
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "false_positive_rate": fp/max(fp+tn,1),
        "threshold": float(threshold),
        "n_test": int(len(y)),
        "n_anomalies": int(np.sum(y))
    }

def psi_numeric(reference, current, bins=10):
    ref = pd.to_numeric(reference, errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
    cur = pd.to_numeric(current, errors="coerce").replace([np.inf,-np.inf],np.nan).dropna()
    if len(ref)==0 or len(cur)==0 or ref.nunique()<2: return np.nan
    edges = np.unique(np.quantile(ref, np.linspace(0,1,bins+1)))
    if len(edges)<3: return np.nan
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(ref, bins=edges)[0].astype(float)
    b = np.histogram(cur, bins=edges)[0].astype(float)
    a = np.clip(a/max(a.sum(),1),1e-6,None); b=np.clip(b/max(b.sum(),1),1e-6,None)
    return float(np.sum((b-a)*np.log(b/a)))

def psi_categorical(reference, current):
    a = reference.fillna("__MISSING__").astype(str).value_counts(normalize=True)
    b = current.fillna("__MISSING__").astype(str).value_counts(normalize=True)
    cats = sorted(set(a.index)|set(b.index))
    pa=np.array([a.get(c,0) for c in cats],dtype=float)
    pb=np.array([b.get(c,0) for c in cats],dtype=float)
    pa=np.clip(pa,1e-6,None); pb=np.clip(pb,1e-6,None)
    pa=pa/pa.sum(); pb=pb/pb.sum()
    return float(np.sum((pb-pa)*np.log(pb/pa)))

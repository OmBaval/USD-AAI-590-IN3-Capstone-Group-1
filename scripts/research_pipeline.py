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
        "PCAReconstruction": PCAReconstruction(n_components=20, random_state=seed),
        "TorchAutoencoder": TorchAutoencoder(random_state=seed)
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


class TorchAutoencoder:
    """Fully connected autoencoder trained only on normal observations.

    Architecture: input -> 128 -> 32 -> 128 -> input.
    Anomaly score: per-row mean squared reconstruction error.
    """
    def __init__(self, random_state=42, epochs=12, batch_size=1024,
                 learning_rate=1e-3, patience=3, device="cpu"):
        self.random_state = random_state
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.patience = patience
        self.device = device

    def fit(self, X):
        import copy
        import torch
        from torch import nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.device_ = torch.device(self.device)
        X = np.asarray(X, dtype=np.float32)
        rng = np.random.default_rng(self.random_state)
        order = rng.permutation(len(X))
        n_val = max(1, int(0.10 * len(X)))
        val_idx, train_idx = order[:n_val], order[n_val:]
        X_train = torch.from_numpy(X[train_idx])
        X_val = torch.from_numpy(X[val_idx])

        class Network(nn.Module):
            def __init__(self, input_dim):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(input_dim, 128), nn.ReLU(),
                    nn.Linear(128, 32), nn.ReLU()
                )
                self.decoder = nn.Sequential(
                    nn.Linear(32, 128), nn.ReLU(),
                    nn.Linear(128, input_dim)
                )
            def forward(self, x):
                return self.decoder(self.encoder(x))

        self.model_ = Network(X.shape[1]).to(self.device_)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.learning_rate)
        loss_fn = nn.MSELoss()
        loader = DataLoader(TensorDataset(X_train), batch_size=self.batch_size,
                            shuffle=True, drop_last=False)
        best_loss, best_state, stale = float("inf"), None, 0
        self.history_ = []
        for epoch in range(self.epochs):
            self.model_.train()
            train_losses = []
            for (batch,) in loader:
                batch = batch.to(self.device_)
                optimizer.zero_grad(set_to_none=True)
                reconstruction = self.model_(batch)
                loss = loss_fn(reconstruction, batch)
                loss.backward()
                optimizer.step()
                train_losses.append(float(loss.detach().cpu()))
            self.model_.eval()
            with torch.no_grad():
                val_batch = X_val.to(self.device_)
                val_loss = float(loss_fn(self.model_(val_batch), val_batch).cpu())
            train_loss = float(np.mean(train_losses))
            self.history_.append({"epoch": epoch + 1,
                                  "train_loss": train_loss,
                                  "validation_loss": val_loss})
            if val_loss < best_loss - 1e-7:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model_.state_dict())
                stale = 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.eval()
        self.input_dim_ = X.shape[1]
        self.best_validation_loss_ = best_loss
        self.epochs_trained_ = len(self.history_)
        # Use the held-out normal validation partition for threshold calibration.
        self.calibration_scores_ = self.score_samples(X[val_idx])
        return self

    def score_samples(self, X):
        import torch
        X = np.asarray(X, dtype=np.float32)
        self.model_.eval()
        scores = []
        with torch.no_grad():
            for start in range(0, len(X), self.batch_size):
                batch = torch.from_numpy(X[start:start+self.batch_size]).to(self.device_)
                reconstruction = self.model_(batch)
                per_row = torch.mean((reconstruction - batch) ** 2, dim=1)
                scores.append(per_row.cpu().numpy())
        return np.concatenate(scores) if scores else np.array([], dtype=float)

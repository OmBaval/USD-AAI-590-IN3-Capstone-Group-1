"""Analysis companion for notebook 07: PyTorch autoencoder extension."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
history = pd.read_csv(RESULTS / "autoencoder_training_history.csv")
autoencoder = pd.read_csv(RESULTS / "autoencoder_metrics_summary.csv")
comparison = pd.read_csv(RESULTS / "final_comparative_summary_with_autoencoder.csv")

print("Autoencoder summary")
print(autoencoder.round(4).to_string(index=False))
print("\nFive-model ROC-AUC comparison")
print(comparison.pivot(index="model", columns="split",
                       values="roc_auc_mean").round(3).to_string())

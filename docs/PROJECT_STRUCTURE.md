# Project structure

- `data/`: 20 supplied compressed CSV subset files (2006–2015).
- `notebooks/`: seven executed notebooks, including the PyTorch autoencoder extension.
- `scripts/`: Python equivalents and experiment runners.
- `src/research_pipeline.py`: preprocessing, four classical detectors, and PyTorch autoencoder.
- `src/run_experiment.py`: complete five-model experiment runner.
- `src/run_autoencoder_experiment.py`: focused autoencoder experiment runner.
- `results/`: original four-model results plus autoencoder metrics, training history, representative outputs, and five-model comparisons.
- `plots/`: EDA, distribution-shift, latency, five-model ROC-AUC/FPR, and autoencoder training plots.
- `reports/`: individual notebook PDF exports and combined executed-notebook PDF.

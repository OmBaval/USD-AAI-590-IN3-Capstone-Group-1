# Project structure and code map

This document maps the repository layout to the AAI-590 code-base requirements.

| Path | Purpose | Capstone element |
|---|---|---|
| `data/` | Compressed Kyoto-2006+ / AnoShift subset CSV files | Dataset inputs |
| `notebooks/01_data_exploration.ipynb` | Dataset inspection and exploratory analysis | Exploratory data analysis |
| `notebooks/02_preprocessing.ipynb` | Feature selection, label handling, and preprocessing | Data cleaning and preprocessing |
| `notebooks/03_distribution_shift.ipynb` | Temporal and feature-distribution analysis | Dataset analysis |
| `notebooks/04_model_implementation.ipynb` | Model construction and score inspection | Model/pipeline design |
| `notebooks/05_model_evaluation.ipynb` | Evaluation metrics and model outputs | Model evaluation |
| `notebooks/06_comparative_analysis.ipynb` | Cross-model and temporal-split comparisons | Model/pipeline analysis |
| `notebooks/07_autoencoder_deep_learning.ipynb` | Autoencoder experiment analysis | Neural-network model analysis |
| `scripts/` | Python exports and command-line/helper scripts corresponding to notebook and experiment work | Executable Python work |
| `src/research_pipeline.py` | Shared data loading, preprocessing, model definitions, scoring, and metrics | Reusable pipeline and model implementation |
| `src/run_experiment.py` | Complete five-model experiment runner | Model training and evaluation |
| `src/run_autoencoder_experiment.py` | Focused PyTorch autoencoder experiment runner | Deep-learning training and evaluation |
| `results/` | Saved metrics, summaries, inventories, and analysis outputs | Experimental evidence |
| `results_dl/` | Focused deep-learning outputs, if present in the checkout | Experimental evidence |
| `plots/` | Saved figures used in analysis and reporting | Visualization |
| `reports/` | PDF exports of notebooks | Submission documentation |
| `docs/data_sha256_manifest.csv` | File-size and SHA-256 inventory for dataset files | Data provenance and integrity |
| `docs/notebook_execution_audit.csv` | Notebook execution record, if present | Execution documentation |
| `DATASET_NOTICE.md` | Dataset provenance, attribution, and license notice | Data governance |
| `requirements.txt` | Python package dependencies | Environment setup |
| `README.md` | Project overview and reproduction instructions | Repository documentation |

## Reproduction entry point

From the repository root, use:

```bash
python -m src.run_experiment \
  --data-dir data \
  --output-dir results_reproduced \
  --samples-per-year 10000 \
  --seeds 42 123 2025
```

Use a smaller sample and one seed for a smoke test before launching the full configured run.

## Important distinction

The saved result files and PDF exports are artifacts from recorded executions. Their presence does not, by itself, prove that the current code can regenerate every artifact. The complete experiment command should be run successfully in a clean environment before making a reproducibility claim.

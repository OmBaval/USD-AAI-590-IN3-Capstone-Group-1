# Evaluating Lightweight Time-Series Anomaly Detection Under Distribution Shift

A reproducible research repository for the AnoShift / Kyoto-2006+ intrusion-detection benchmark. It includes the supplied compressed CSV datasets, seven executed Jupyter notebooks, equivalent Python scripts, reusable model/preprocessing code, experiment outputs, figures, and PDF exports of every notebook.

## Repository contents

```text
AnoShift-Distribution-Shift-Research/
├── data/                         # All 20 supplied .csv.gz files
├── notebooks/                    # Seven executed .ipynb notebooks
├── scripts/                      # .py equivalents of notebooks + CLI runner
├── src/
│   ├── research_pipeline.py       # Shared preprocessing, models and metrics
│   ├── run_experiment.py          # Reproducible five-model CLI runner
│   └── run_autoencoder_experiment.py # Focused PyTorch experiment runner
├── results/                       # Dataset audit, per-year metrics, summaries, PSI
├── plots/                         # Saved research figures
├── reports/
│   ├── 01_data_exploration.pdf
│   ├── 02_preprocessing.pdf
│   ├── 03_distribution_shift.pdf
│   ├── 04_model_implementation.pdf
│   ├── 05_model_evaluation.pdf
│   ├── 06_comparative_analysis.pdf
│   ├── 07_autoencoder_deep_learning.pdf
│   └── All_Executed_Notebooks.pdf # Combined PDF
├── docs/                          # Dataset notes and execution audit
├── requirements.txt
├── DATASET_NOTICE.md
├── CITATION.cff
└── README.md
```

## Dataset files included

All 20 uploaded `.csv.gz` files are included in `data/`:
- `2006_subset.csv.gz` through `2015_subset.csv.gz`
- `2006_subset_valid.csv.gz` through `2015_subset_valid.csv.gz`

The files were copied unchanged from the supplied uploads. `docs/data_sha256_manifest.csv` records file sizes and SHA-256 checksums.

## Primary temporal evaluation protocol

The primary experiment follows the AnoShift temporal evaluation grouping:

| Group | Years | Files |
|---|---|---|
| Training | 2006–2010 | `YYYY_subset.csv.gz` |
| IID validation | 2006–2010 | `YYYY_subset_valid.csv.gz` |
| NEAR OOD | 2011–2013 | `YYYY_subset.csv.gz` |
| FAR OOD | 2014–2015 | `YYYY_subset.csv.gz` |

The additional validation files for 2011–2015 are included and inventoried, but are not used in the primary OOD test split.

## Labels and features

- Label column: `18`
- `1`: normal / inlier
- `-1` and `-2`: anomaly / outlier
- Model input: columns `0`–`13` (14 conventional benchmark features)
- Categorical features: columns `0`, `1`, `2`, `3`, `13`
- Numeric features: columns `4`–`12`
- Timestamp, label, and remaining auxiliary/protocol fields are excluded from model input.

The preprocessing pipeline one-hot encodes categorical columns and robust-scales numeric columns. The preprocessor is fitted on normal training observations only; unseen test categories are ignored.

## Models implemented

1. Robust Z-Score using median and median absolute deviation
2. Isolation Forest
3. Histogram-Based Outlier Score (HBOS)
4. PCA reconstruction error
5. PyTorch fully connected autoencoder (312–128–32–128–312), trained on normal traffic only

All models are trained on normal-only observations. The four classical baselines use the 99th percentile of training-normal scores. The PyTorch autoencoder uses a held-out 10% normal validation partition for early stopping and 99th-percentile threshold calibration. Test labels are used only for evaluation.

### Deep-learning extension

The capstone now includes a fully connected PyTorch autoencoder to meet the course requirement for at least one neural-network/deep-learning-based model. Its architecture is 312 → 128 → 32 → 128 → 312, with ReLU hidden activations, Adam optimization, mean-squared reconstruction loss, batch size 1,024, up to 12 epochs, and early-stopping patience of 3. It is trained only on normal observations. Reconstruction MSE is the anomaly score.

The extension was evaluated with the same 50,000-row normal training design, 10,000-row stratified test samples per year, three seeds (42, 123, 2025), and IID/NEAR/FAR chronology. The autoencoder's mean ROC-AUC was 0.809 IID, 0.423 NEAR, and 0.252 FAR. Its FAR false-positive rate at the calibrated threshold was 0.743. This is an important negative result: the autoencoder performs well on same-period traffic but does not generalize robustly to later traffic in this configuration. It is included as a required deep-learning comparator, not presented as the best detector.

## Executed experiment and results

The saved multi-seed experiment uses:
- 10,000 normal training observations sampled from each training year (50,000 total per seed)
- 10,000 stratified test observations per test year
- Three seeds: `42`, `123`, `2025`
- The original four baselines produced 120 model-year-seed rows; the autoencoder adds 30 rows, for 150 evaluations across five models.

Primary output files:
- `results/metrics_by_year_seed.csv` — 120 model/year/seed evaluation rows
- `results/metrics_summary.csv` — original four-baseline mean and standard deviation by temporal split
- `results/final_comparative_summary_with_autoencoder.csv` — five-model comparison including the autoencoder
- `results/metrics_by_year_seed_all_models.csv` — combined 150-row per-year/per-seed evaluation table
- `results/metrics_summary_all_models.csv` — five-model summary table
- `results/autoencoder_metrics_by_year_seed.csv` and `results/autoencoder_metrics_summary.csv`
- `results/autoencoder_training_history.csv` — per-epoch training and validation losses
- `results/autoencoder_representative_outputs.csv` — actual feature rows, anomaly scores, threshold decisions and ground-truth labels
- `results/feature_shift_psi_by_year.csv` — feature-level Population Stability Index
- `results/dataset_inventory.csv` — row and label counts for all 20 files
- `results/training_inventory.csv`, `results/test_inventory.csv`
- `results/notebook_execution_audit.csv`

### Sample-based mean ROC-AUC

| Model | IID | NEAR | FAR |
|---|---:|---:|---:|
| HBOS | 0.745 | 0.890 | 0.584 |
| Isolation Forest | 0.300 | 0.213 | 0.232 |
| PCA Reconstruction | 0.776 | 0.389 | 0.239 |
| Robust Z-Score | 0.657 | 0.477 | 0.554 |
| PyTorch Autoencoder | 0.809 | 0.423 | 0.252 |

These are results from this repository's executed, sample-based implementation. They are not presented as the published paper's benchmark numbers. Each test year is represented by a stratified 10,000-row sample rather than the complete source file. Repeat with larger/full test sets and additional seeds before treating the results as final thesis estimates. Latency depends on hardware and runtime.

## Setup

Python 3.10+ is recommended.

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

## Run the experiment from Python

Run from the repository root:

```bash
python -m src.run_experiment --data-dir data --output-dir results --samples-per-year 10000 --seeds 42 123 2025

# Run only the PyTorch autoencoder extension (faster than rerunning all five models)
python -m src.run_autoencoder_experiment --data-dir data --output-dir results_dl --samples-per-year 10000 --seeds 42 123 2025
```

For a larger experiment, increase `--samples-per-year`. Use caution with RAM when increasing sample size because one-hot encoding expands the feature matrix.

## Run the notebooks

Open the repository root in JupyterLab or VS Code, then execute notebooks in order:

1. `01_data_exploration.ipynb`
2. `02_preprocessing.ipynb`
3. `03_distribution_shift.ipynb`
4. `04_model_implementation.ipynb`
5. `05_model_evaluation.ipynb`
6. `06_comparative_analysis.ipynb`
7. `07_autoencoder_deep_learning.ipynb`

The notebooks are saved with their executed cell outputs. Notebook 05 reads the saved metrics generated by the experiment runner; rerun the CLI command first if you want to refresh the experiment.

## Run the Python alternatives

The `scripts/` directory contains `.py` exports corresponding to the notebooks, including `07_autoencoder_deep_learning.py` and `run_autoencoder_experiment.py`. The primary standalone entry point is `src/run_experiment.py`. The shared reusable implementation is `src/research_pipeline.py`.

## PDFs

The `reports/` directory contains a PDF export for each notebook and a combined `All_Executed_Notebooks.pdf` (now 19 pages). The PDFs include notebook narrative, code cells, available text outputs/tables, and relevant saved plots.

## Git setup

```bash
git init
git add .
git commit -m "Initial AnoShift research project"
```

Create a new empty GitHub repository, then connect and push:

```bash
git branch -M main
git remote add origin https://github.com/<YOUR-USERNAME>/<YOUR-REPOSITORY>.git
git push -u origin main
```

The largest included dataset file is below GitHub's standard 100 MB per-file limit in this supplied package. The repository is nevertheless large because it includes all source data. If you later add larger files, use Git LFS or an external dataset release.

## References

- AnoShift source repository: https://github.com/bit-ml/AnoShift
- AnoShift paper / benchmark: NeurIPS 2022, *A Benchmark for Anomaly Detection in Time Series* (see the official AnoShift repository for the canonical paper citation and split details).
- Dataset landing page: https://zenodo.org/records/7311018

See `DATASET_NOTICE.md` for provenance and redistribution notes.

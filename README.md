# Evaluating Lightweight Time-Series Anomaly Detection Under Distribution Shift

**AAI-590 Capstone — Group 1**

This repository studies how lightweight unsupervised anomaly detectors behave when network-traffic data changes over time. The experiments use the Kyoto-2006+ data distributed with the AnoShift benchmark and compare four classical detectors with a PyTorch autoencoder.

## Research question

How reliably do lightweight unsupervised anomaly-detection methods generalize from historical normal traffic to observations drawn from the same period and later periods with distribution shift?

## Repository contents

```text
.
├── data/                 # 20 compressed CSV subset files (if retained in this clone)
├── notebooks/            # Seven Jupyter notebooks
├── scripts/              # Python exports and helper/experiment scripts
├── src/
│   ├── research_pipeline.py
│   ├── run_experiment.py
│   └── run_autoencoder_experiment.py
├── results/              # Saved metrics, inventories, and representative outputs
├── results_dl/           # Focused autoencoder experiment outputs, if retained
├── plots/                # Figures generated during analysis
├── reports/              # PDF exports of notebooks
├── docs/                 # Dataset manifest and project documentation
├── DATASET_NOTICE.md
├── requirements.txt
└── CITATION.cff
```

The exact contents may vary by branch/release. The seven notebooks cover data exploration, preprocessing, distribution shift, model implementation, evaluation, comparative analysis, and the autoencoder extension.

## Dataset and provenance

The project uses 20 compressed CSV subset files associated with the Kyoto-2006+ / AnoShift benchmark. The original Zenodo record describes the benchmark and provides the source dataset (8.1 GB): <https://doi.org/10.5281/zenodo.7311018>.

The repository's compressed subset files are not the full 8.1 GB source archive. The primary experiment samples observations from the supplied subset files. See [DATASET_NOTICE.md](DATASET_NOTICE.md) for attribution, license information, and redistribution notes. See `docs/data_sha256_manifest.csv` for recorded file sizes and SHA-256 hashes.

## Experimental protocol

The current implementation uses the following temporal grouping:

| Role | Years | Files |
|---|---:|---|
| Normal-only training pool | 2006–2010 | `YYYY_subset.csv.gz` |
| IID evaluation | 2006–2010 | `YYYY_subset_valid.csv.gz` |
| NEAR OOD evaluation | 2011–2013 | `YYYY_subset.csv.gz` |
| FAR OOD evaluation | 2014–2015 | `YYYY_subset.csv.gz` |

The label column is `18`. Label `1` is treated as normal; labels `-1` and `-2` are treated as anomalies. The model input uses columns `0`–`13`, with categorical columns `0`, `1`, `2`, `3`, and `13`, and numeric columns `4`–`12`.

Preprocessing uses one-hot encoding for categorical features and robust scaling for numeric features. The preprocessor is fitted on the normal-only training data. Unknown categorical levels in evaluation data are ignored.

### Sampling and interpretation

The saved primary experiment uses up to 10,000 normal training observations from each training year (up to 50,000 total per seed), up to 10,000 stratified test observations per evaluation year, and seeds `42`, `123`, and `2025`.

These are **sample-based results**, not a full-file evaluation. The reported metrics describe this implementation and sampling protocol; they should not be represented as the published AnoShift paper's benchmark results. Results may change with larger samples, different seeds, or full-dataset evaluation.

## Models

1. Robust Z-Score
2. Isolation Forest
3. Histogram-Based Outlier Score (HBOS)
4. PCA reconstruction error
5. Fully connected PyTorch autoencoder

The autoencoder architecture is 312–128–32–128–312 for the current encoded feature space. It uses ReLU hidden activations, Adam, mean-squared reconstruction loss, and normal-only training data. A held-out normal validation partition is used for early stopping and threshold calibration. The reconstruction MSE is the anomaly score.

The autoencoder is included as the required neural-network/deep-learning model. Its current sample-based results show a substantial decline in ROC-AUC from IID to later temporal splits; this negative result is retained rather than presented as a model advantage.

## Environment setup

Use Python 3.10 or later. Create and activate a virtual environment:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
# .venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the complete five-model experiment

Run this command from the repository root:

```bash
python -m src.run_experiment \
  --data-dir data \
  --output-dir results_reproduced \
  --samples-per-year 10000 \
  --seeds 42 123 2025
```

This is the primary reproduction command. It trains and evaluates all five models in one run and writes per-year/per-seed metrics, a grouped summary, and autoencoder training history to the specified output directory.

For a smaller smoke test, use a lower sample count and one seed:

```bash
python -m src.run_experiment \
  --data-dir data \
  --output-dir results_smoke \
  --samples-per-year 1000 \
  --seeds 42
```

A smoke test verifies the pipeline path but does not reproduce the reported 10,000-row experiment.

### Run only the autoencoder

```bash
python -m src.run_autoencoder_experiment \
  --data-dir data \
  --output-dir results_autoencoder_reproduced \
  --samples-per-year 10000 \
  --seeds 42 123 2025
```

This focused runner is useful for iterating on the deep-learning model. It is not a replacement for the complete five-model run when reproducing the comparative experiment.

## Run the notebooks

Launch Jupyter from the repository root:

```bash
jupyter lab
```

Run the notebooks in numerical order:

1. `01_data_exploration.ipynb`
2. `02_preprocessing.ipynb`
3. `03_distribution_shift.ipynb`
4. `04_model_implementation.ipynb`
5. `05_model_evaluation.ipynb`
6. `06_comparative_analysis.ipynb`
7. `07_autoencoder_deep_learning.ipynb`

Some analysis notebooks read saved result files. Run the relevant experiment runner first if you want to refresh those outputs. Notebook PDF exports in `reports/` should be regenerated after changing notebook content or outputs.

## Results and outputs

The experiment runner writes:

- `metrics_by_year_seed.csv` — one row per model, test year, and seed.
- `metrics_summary.csv` — mean and standard deviation summaries by model and temporal split.
- `autoencoder_training_history.csv` — per-epoch training and validation loss for the autoencoder.

Other analysis artifacts in the repository may include dataset inventories, feature-shift statistics, representative predictions, plots, and notebook PDF exports. These are saved outputs from the corresponding analysis steps; do not assume that every such artifact is regenerated by the single CLI command above.

## Reproducibility notes

- Run commands from the repository root.
- Keep the data files in the directory passed through `--data-dir`.
- Record the Python and package versions used for a final reproduction.
- Preserve the selected seeds and sample sizes when comparing runs.
- A successful smoke test is not evidence that the full experiment has completed.
- The saved outputs currently in the repository should be treated as the recorded experiment artifacts; independently rerun the full command before claiming that the current code has reproduced them.

## References

- Dragoi, M., Burceanu, E., Haller, E., Manolache, A., & Brad, F. *AnoShift: A distribution shift benchmark for unsupervised anomaly detection*. Zenodo (2022). <https://doi.org/10.5281/zenodo.7311018>
- Official benchmark repository: <https://github.com/bit-ml/AnoShift>

See [DATASET_NOTICE.md](DATASET_NOTICE.md) for dataset attribution and license information.

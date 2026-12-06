# Project structure and workflow

- `data/`: the 20 original compressed dataset files.
- `notebooks/`: executed analysis, preprocessing, drift, model, evaluation and comparison notebooks.
- `scripts/`: Python exports of each notebook plus shared pipeline and runner.
- `src/`: reusable Python implementation and CLI experiment runner.
- `results/`: source inventory, PSI values, model-level/year-level metrics and execution audit.
- `plots/`: saved visualizations.
- `reports/`: PDF versions of notebooks.

Recommended workflow: environment setup → Notebook 01 → Notebook 02 → Notebook 03 → Notebook 04 → run `python -m src.run_experiment ...` → Notebook 05 → Notebook 06.

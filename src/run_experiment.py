"""Run the five-model AnoShift temporal anomaly-detection experiment.

Execute from the repository root:
    python -m src.run_experiment --data-dir data --output-dir results_reproduced
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.research_pipeline import (
    build_models,
    evaluate_scores,
    load_tests,
    load_training,
    make_preprocessor,
)


def run(
    data_dir: str | Path,
    output_dir: str | Path,
    samples_per_year: int,
    seeds: list[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train and evaluate all configured models for each random seed.

    Test samples are held constant across training seeds (the test loader uses
    a fixed seed) so model comparisons use the same evaluation observations.
    Classical-model thresholds are calibrated from training-normal scores.
    The autoencoder threshold is calibrated from its held-out normal
    validation scores, exposed by ``calibration_scores_``.
    """
    if samples_per_year < 1:
        raise ValueError("samples_per_year must be a positive integer.")
    if not seeds:
        raise ValueError("Provide at least one random seed.")

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    required_files = [
        data_dir / f"{year}_subset.csv.gz" for year in range(2006, 2016)
    ]
    required_files += [
        data_dir / f"{year}_subset_valid.csv.gz" for year in range(2006, 2011)
    ]
    missing = [path for path in required_files if not path.is_file()]
    if missing:
        missing_text = "\n".join(str(path) for path in missing)
        raise FileNotFoundError(
            "Required dataset files are missing:\n" + missing_text
        )

    metric_rows: list[dict] = []
    autoencoder_history: list[dict] = []
    train_audits: list[pd.DataFrame] = []
    test_audits: list[pd.DataFrame] = []

    for seed in seeds:
        print(f"\n=== Training seed: {seed} ===")

        X_train_raw, train_audit = load_training(
            data_dir, n_per_year=samples_per_year, seed=seed
        )
        tests, test_audit = load_tests(
            data_dir, n_per_year=samples_per_year, seed=1000
        )
        train_audit = train_audit.assign(seed=seed)
        test_audit = test_audit.assign(seed=seed)
        train_audits.append(train_audit)
        test_audits.append(test_audit)

        preprocessor = make_preprocessor()
        prep_start = time.perf_counter()
        X_train = preprocessor.fit_transform(X_train_raw).astype(np.float32)
        preprocessing_seconds = time.perf_counter() - prep_start

        fitted_models = {}
        fit_seconds = {}
        for model_name, model in build_models(seed=seed).items():
            fit_start = time.perf_counter()
            model.fit(X_train)
            fit_seconds[model_name] = time.perf_counter() - fit_start
            fitted_models[model_name] = model

            if model_name == "TorchAutoencoder":
                for epoch_record in model.history_:
                    autoencoder_history.append(
                        {
                            "seed": seed,
                            **epoch_record,
                            "epochs_trained": model.epochs_trained_,
                            "best_validation_loss": model.best_validation_loss_,
                        }
                    )

        thresholds = {}
        for model_name, model in fitted_models.items():
            if model_name == "TorchAutoencoder":
                calibration_scores = model.calibration_scores_
            else:
                calibration_scores = model.score_samples(X_train)

            if len(calibration_scores) == 0:
                raise RuntimeError(
                    f"{model_name} returned no calibration scores for seed {seed}."
                )
            thresholds[model_name] = float(
                np.quantile(calibration_scores, 0.99)
            )

        for year, test_pack in tests.items():
            X_test = preprocessor.transform(test_pack["X_raw"]).astype(
                np.float32
            )
            y_test = test_pack["y"]

            for model_name, model in fitted_models.items():
                inference_start = time.perf_counter()
                anomaly_scores = model.score_samples(X_test)
                inference_seconds = time.perf_counter() - inference_start

                if not np.isfinite(anomaly_scores).all():
                    raise ValueError(
                        f"{model_name} produced non-finite scores "
                        f"for year {year}, seed {seed}."
                    )

                metrics = evaluate_scores(
                    y_test, anomaly_scores, thresholds[model_name]
                )
                metrics.update(
                    {
                        "seed": seed,
                        "model": model_name,
                        "year": year,
                        "split": test_pack["split"],
                        "fit_seconds": fit_seconds[model_name],
                        "preprocessing_fit_seconds": preprocessing_seconds,
                        "inference_seconds": inference_seconds,
                        "inference_ms_per_row": (
                            inference_seconds * 1000 / max(len(y_test), 1)
                        ),
                        "throughput_rows_per_second": (
                            len(y_test) / max(inference_seconds, 1e-12)
                        ),
                        "training_rows": len(X_train),
                        "transformed_features": X_train.shape[1],
                    }
                )
                metric_rows.append(metrics)

        # Persist after each seed so an interrupted multi-seed run retains
        # completed-seed metrics rather than losing all progress.
        partial = pd.DataFrame(metric_rows)
        partial.to_csv(
            output_dir / "metrics_by_year_seed_partial.csv", index=False
        )
        print(f"Completed seed {seed}: {len(partial)} evaluation rows.")

    results = pd.DataFrame(metric_rows)
    summary = results.groupby(["model", "split"], as_index=False).agg(
        roc_auc_mean=("roc_auc", "mean"),
        roc_auc_std=("roc_auc", "std"),
        pr_auc_mean=("pr_auc", "mean"),
        pr_auc_std=("pr_auc", "std"),
        precision_mean=("precision", "mean"),
        recall_mean=("recall", "mean"),
        f1_mean=("f1", "mean"),
        f1_std=("f1", "std"),
        fpr_mean=("false_positive_rate", "mean"),
        fit_seconds_mean=("fit_seconds", "mean"),
        inference_ms_per_row_mean=("inference_ms_per_row", "mean"),
        throughput_rows_per_second_mean=("throughput_rows_per_second", "mean"),
    )

    results.to_csv(output_dir / "metrics_by_year_seed.csv", index=False)
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)
    pd.DataFrame(autoencoder_history).to_csv(
        output_dir / "autoencoder_training_history.csv", index=False
    )
    pd.concat(train_audits, ignore_index=True).to_csv(
        output_dir / "training_inventory_by_seed.csv", index=False
    )
    pd.concat(test_audits, ignore_index=True).to_csv(
        output_dir / "test_inventory_by_seed.csv", index=False
    )

    partial_path = output_dir / "metrics_by_year_seed_partial.csv"
    if partial_path.exists():
        partial_path.unlink()

    print("\n=== Experiment summary ===")
    print(summary.round(4).to_string(index=False))
    print(f"\nSaved {len(results)} evaluation rows to: {output_dir.resolve()}")
    return results, summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the five-model AnoShift temporal evaluation."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--samples-per-year", type=int, default=10_000)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 123, 2025],
        help="One or more random seeds.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        samples_per_year=args.samples_per_year,
        seeds=args.seeds,
    )

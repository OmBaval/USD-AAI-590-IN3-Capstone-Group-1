from pathlib import Path
import argparse, time
import numpy as np
import pandas as pd
from src.research_pipeline import (
    load_training, load_tests, make_preprocessor, build_models, evaluate_scores
)

def run(data_dir, output_dir, samples_per_year, seeds):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    autoencoder_history = []
    for seed in seeds:
        print(f"Seed {seed}")
        X_train_raw, train_audit = load_training(
            data_dir, n_per_year=samples_per_year, seed=seed
        )
        tests, test_audit = load_tests(
            data_dir, n_per_year=samples_per_year, seed=1000
        )
        prep = make_preprocessor()
        t0 = time.perf_counter()
        X_train = prep.fit_transform(X_train_raw).astype(np.float32)
        prep_seconds = time.perf_counter() - t0

        models = build_models(seed=seed)
        fitted, fit_seconds = {}, {}
        for name, model in models.items():
            t0 = time.perf_counter()
            model.fit(X_train)
            fit_seconds[name] = time.perf_counter() - t0
            fitted[name] = model
            if name == "TorchAutoencoder":
                for item in model.history_:
                    autoencoder_history.append({"seed": seed, **item,
                        "epochs_trained": model.epochs_trained_,
                        "best_validation_loss": model.best_validation_loss_})

        thresholds = {}
        for name, model in fitted.items():
            calibration_scores = (model.calibration_scores_
                                  if name == "TorchAutoencoder"
                                  else model.score_samples(X_train))
            thresholds[name] = float(np.quantile(calibration_scores, 0.99))

        for year, pack in tests.items():
            X_test = prep.transform(pack["X_raw"]).astype(np.float32)
            y = pack["y"]
            for name, model in fitted.items():
                t0 = time.perf_counter()
                scores = model.score_samples(X_test)
                inference_seconds = time.perf_counter() - t0
                metrics = evaluate_scores(y, scores, thresholds[name])
                metrics.update({
                    "seed": seed, "model": name, "year": year,
                    "split": pack["split"],
                    "fit_seconds": fit_seconds[name],
                    "preprocessing_fit_seconds": prep_seconds,
                    "inference_seconds": inference_seconds,
                    "inference_ms_per_row": inference_seconds * 1000 / len(y),
                    "throughput_rows_per_second": len(y) / max(inference_seconds, 1e-12),
                    "training_rows": len(X_train),
                    "transformed_features": X_train.shape[1]
                })
                rows.append(metrics)
    result = pd.DataFrame(rows)
    pd.DataFrame(autoencoder_history).to_csv(
        output_dir / "autoencoder_training_history.csv", index=False
    )
    result.to_csv(output_dir / "metrics_by_year_seed.csv", index=False)
    summary = result.groupby(["model", "split"], as_index=False).agg(
        roc_auc_mean=("roc_auc", "mean"), roc_auc_std=("roc_auc", "std"),
        pr_auc_mean=("pr_auc", "mean"), pr_auc_std=("pr_auc", "std"),
        precision_mean=("precision", "mean"), recall_mean=("recall", "mean"),
        f1_mean=("f1", "mean"), f1_std=("f1", "std"),
        fpr_mean=("false_positive_rate", "mean"),
        fit_seconds_mean=("fit_seconds", "mean"),
        inference_ms_per_row_mean=("inference_ms_per_row", "mean"),
        throughput_rows_per_second_mean=("throughput_rows_per_second", "mean")
    )
    summary.to_csv(output_dir / "metrics_summary.csv", index=False)
    print(summary.round(4).to_string(index=False))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--samples-per-year", type=int, default=10000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42,123,2025])
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, args.samples_per_year, args.seeds)

from pathlib import Path
import argparse, time
import numpy as np
import pandas as pd
from src.research_pipeline import (
    load_training, load_tests, make_preprocessor, TorchAutoencoder,
    evaluate_scores, FEATURE_COLS
)

def run(data_dir, output_dir, samples_per_year=10000, seeds=(42,123,2025)):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    from src.research_pipeline import load_file
    data_dir = Path(data_dir)
    print("Loading chronological test samples once...", flush=True)
    tests, test_audit = load_tests(data_dir, n_per_year=samples_per_year, seed=1000)
    test_audit.to_csv(output_dir / "autoencoder_test_inventory.csv", index=False)
    print("Loading five-year normal training pool once...", flush=True)
    training_parts = []
    for year in range(2006, 2011):
        frame = load_file(data_dir / f"{year}_subset.csv.gz")
        training_parts.append(frame.loc[frame["y"] == 0, FEATURE_COLS].copy())
    training_pool = pd.concat(training_parts, ignore_index=True)
    rows, histories, examples = [], [], []
    for seed in seeds:
        print(f"Training autoencoder | seed={seed}", flush=True)
        sampled_parts = []
        for year_idx, year_frame in enumerate(training_parts):
            sampled_parts.append(year_frame.sample(
                n=min(samples_per_year, len(year_frame)),
                random_state=seed
            ))
        X_train_raw = pd.concat(sampled_parts, ignore_index=True)
        prep = make_preprocessor()
        t0 = time.perf_counter()
        X_train = prep.fit_transform(X_train_raw).astype(np.float32)
        prep_seconds = time.perf_counter() - t0

        model = TorchAutoencoder(random_state=seed, epochs=12,
                                 batch_size=1024, learning_rate=1e-3,
                                 patience=3, device="cpu")
        t0 = time.perf_counter()
        model.fit(X_train)
        fit_seconds = time.perf_counter() - t0
        threshold = float(np.quantile(model.calibration_scores_, 0.99))
        for item in model.history_:
            histories.append({"seed": seed, **item,
                              "epochs_trained": model.epochs_trained_,
                              "best_validation_loss": model.best_validation_loss_,
                              "fit_seconds": fit_seconds})
        for year, pack in tests.items():
            X_test = prep.transform(pack["X_raw"]).astype(np.float32)
            t0 = time.perf_counter()
            scores = model.score_samples(X_test)
            inference_seconds = time.perf_counter() - t0
            y = pack["y"]
            metrics = evaluate_scores(y, scores, threshold)
            metrics.update({
                "seed": seed, "model": "TorchAutoencoder", "year": year,
                "split": pack["split"], "fit_seconds": fit_seconds,
                "preprocessing_fit_seconds": prep_seconds,
                "inference_seconds": inference_seconds,
                "inference_ms_per_row": inference_seconds * 1000 / len(y),
                "throughput_rows_per_second": len(y) / max(inference_seconds, 1e-12),
                "training_rows": len(X_train),
                "transformed_features": X_train.shape[1],
                "epochs_trained": model.epochs_trained_,
                "best_validation_loss": model.best_validation_loss_
            })
            rows.append(metrics)
            if seed == seeds[0] and year in (2006, 2012, 2015):
                # Save one real example per available confusion-matrix outcome.
                pred = (scores > threshold).astype(int)
                outcome_masks = {
                    "true_positive": (pred == 1) & (y == 1),
                    "false_positive": (pred == 1) & (y == 0),
                    "true_negative": (pred == 0) & (y == 0),
                    "false_negative": (pred == 0) & (y == 1)
                }
                for outcome, mask in outcome_masks.items():
                    candidates = np.flatnonzero(mask)
                    if len(candidates):
                        idx = int(candidates[0])
                        item = {c: pack["X_raw"].iloc[idx][c] for c in FEATURE_COLS}
                        item.update({"year": year, "split": pack["split"],
                                     "outcome": outcome,
                                     "anomaly_score": float(scores[idx]),
                                     "threshold": threshold,
                                     "predicted_anomaly": int(pred[idx]),
                                     "ground_truth_anomaly": int(y[idx])})
                        examples.append(item)
        print(f"  epochs={model.epochs_trained_}, fit={fit_seconds:.1f}s, threshold={threshold:.6f}", flush=True)
    result = pd.DataFrame(rows)
    result.to_csv(output_dir / "autoencoder_metrics_by_year_seed.csv", index=False)
    summary = result.groupby("split", as_index=False).agg(
        roc_auc_mean=("roc_auc","mean"), roc_auc_std=("roc_auc","std"),
        pr_auc_mean=("pr_auc","mean"), f1_mean=("f1","mean"),
        precision_mean=("precision","mean"), recall_mean=("recall","mean"),
        fpr_mean=("false_positive_rate","mean"),
        fit_seconds_mean=("fit_seconds","mean"),
        inference_ms_per_row_mean=("inference_ms_per_row","mean"),
        throughput_rows_per_second_mean=("throughput_rows_per_second","mean"),
        epochs_mean=("epochs_trained","mean")
    )
    summary.to_csv(output_dir / "autoencoder_metrics_summary.csv", index=False)
    pd.DataFrame(histories).to_csv(output_dir / "autoencoder_training_history.csv", index=False)
    pd.DataFrame(examples).to_csv(output_dir / "autoencoder_representative_outputs.csv", index=False)
    print(summary.round(4).to_string(index=False), flush=True)
    return result, summary

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output-dir", default="results_dl")
    p.add_argument("--samples-per-year", type=int, default=10000)
    p.add_argument("--seeds", type=int, nargs="+", default=[42,123,2025])
    a = p.parse_args()
    run(a.data_dir, a.output_dir, a.samples_per_year, a.seeds)

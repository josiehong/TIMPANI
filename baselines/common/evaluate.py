"""
Shared evaluation utilities for all baseline methods.
Computes MAE, MedAE, R² and writes results to CSV.
No imports from scripts/ or timp/.
"""
import os
import csv
import time
import numpy as np
from datetime import datetime
from sklearn.metrics import median_absolute_error, r2_score


def compute_metrics(y_true, y_pred):
    """
    Compute MAE, MedAE, R² from true and predicted RT values.

    Parameters
    ----------
    y_true, y_pred : array-like of floats (in original RT units)

    Returns
    -------
    dict with keys: MAE, MedAE, R2
    """
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    mae = float(np.mean(np.abs(y_true - y_pred)))
    medae = float(median_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": round(mae, 4), "MedAE": round(medae, 4), "R2": round(r2, 4)}


_FOLD_CSV_HEADER = [
    "timestamp", "method", "target_dataset", "fold",
    "MAE", "MedAE", "R2", "train_sec", "infer_sec",
]

_SUMMARY_CSV_HEADER = [
    "method", "target_dataset",
    "MAE_mean", "MAE_std",
    "MedAE_mean", "MedAE_std",
    "R2_mean", "R2_std",
    "train_sec_mean",
]


def save_fold_result(results_dir, method, target_dataset, fold, metrics, train_sec, infer_sec):
    """
    Append one fold's result to {results_dir}/{method}_{target_dataset}.csv.

    Parameters
    ----------
    metrics    : dict with keys MAE, MedAE, R2
    train_sec  : float — training wall time in seconds
    infer_sec  : float — inference wall time in seconds
    """
    os.makedirs(results_dir, exist_ok=True)
    out_path = os.path.join(results_dir, f"{method}_{target_dataset}.csv")
    write_header = not os.path.exists(out_path)

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "method": method,
        "target_dataset": target_dataset,
        "fold": fold,
        "MAE": metrics["MAE"],
        "MedAE": metrics["MedAE"],
        "R2": metrics["R2"],
        "train_sec": round(train_sec, 2),
        "infer_sec": round(infer_sec, 4),
    }

    with open(out_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_FOLD_CSV_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_summary(results_dir, method, target_dataset):
    """
    Read per-fold CSV for (method, target_dataset), compute mean±std, append to summary.csv.
    """
    import pandas as pd

    fold_csv = os.path.join(results_dir, f"{method}_{target_dataset}.csv")
    if not os.path.exists(fold_csv):
        print(f"[evaluate] No fold CSV found: {fold_csv}")
        return

    df = pd.read_csv(fold_csv)
    summary_path = os.path.join(results_dir, "summary.csv")
    write_header = not os.path.exists(summary_path)

    row = {
        "method": method,
        "target_dataset": target_dataset,
        "MAE_mean": round(df["MAE"].mean(), 4),
        "MAE_std": round(df["MAE"].std(), 4),
        "MedAE_mean": round(df["MedAE"].mean(), 4),
        "MedAE_std": round(df["MedAE"].std(), 4),
        "R2_mean": round(df["R2"].mean(), 4),
        "R2_std": round(df["R2"].std(), 4),
        "train_sec_mean": round(df["train_sec"].mean(), 2),
    }

    with open(summary_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_SUMMARY_CSV_HEADER)
        if write_header:
            writer.writeheader()
        writer.writerow(row)

    print(f"[{method}] {target_dataset}: MAE={row['MAE_mean']:.4f}±{row['MAE_std']:.4f}, "
          f"R2={row['R2_mean']:.4f}±{row['R2_std']:.4f}")


class Timer:
    """Simple context manager for timing code blocks."""
    def __init__(self):
        self.elapsed = 0.0

    def __enter__(self):
        self._start = time.time()
        return self

    def __exit__(self, *args):
        self.elapsed = time.time() - self._start

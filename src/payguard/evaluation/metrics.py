"""Comprehensive fraud evaluation metrics: PR-AUC, calibration, slices, latency."""

from __future__ import annotations

import time
from typing import Any, Callable

import numpy as np
import pandas as pd


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) across uniform probability bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (count / n) * abs(acc - conf)
    return float(ece)


def select_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Pick decision threshold on the VALIDATION set maximizing F1 score."""
    from sklearn.metrics import precision_recall_curve

    prec, rec, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    f1 = (2.0 * prec[:-1] * rec[:-1]) / np.maximum(1e-12, prec[:-1] + rec[:-1])
    best_idx = int(np.argmax(f1))
    return float(np.clip(thresholds[best_idx], 0.01, 0.99))


def recall_at_fpr(y_true: np.ndarray, y_prob: np.ndarray, max_fpr: float = 0.01) -> float:
    """Recall achievable while keeping False Positive Rate <= max_fpr."""
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = np.where(fpr <= max_fpr)[0]
    if len(valid) == 0:
        return 0.0
    return float(tpr[valid[-1]])


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    threshold: float,
    fraud_patterns: pd.Series | None = None,
) -> dict[str, Any]:
    """Compute full suite of fraud detection metrics at a given threshold."""
    from sklearn.metrics import (
        average_precision_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    y_pred = (y_prob >= threshold).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    fpr = float(fp / max(1, fp + tn))

    metrics: dict[str, Any] = {
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 5),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 5),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 5),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "true_negatives": int(tn),
        "fpr": round(fpr, 6),
        "recall_at_1pct_fpr": round(recall_at_fpr(y_true, y_prob, max_fpr=0.01), 5),
        "brier_score": round(float(brier_score_loss(y_true, y_prob)), 6),
        "ece": round(expected_calibration_error(y_true, y_prob, n_bins=10), 6),
    }

    if fraud_patterns is not None:
        patterns = fraud_patterns.to_numpy()
        slice_recalls: dict[str, float] = {}
        coordinated_mask = np.isin(patterns, ["smurfing_fanout", "mule_chain", "shared_device_ring"])
        if np.any(coordinated_mask):
            slice_recalls["coordinated_fraud_recall"] = round(
                float(np.mean(y_pred[coordinated_mask] == 1)), 5
            )
        for pat in ["isolated_ato", "smurfing_fanout", "mule_chain", "shared_device_ring"]:
            mask = patterns == pat
            if np.any(mask):
                slice_recalls[f"recall_{pat}"] = round(float(np.mean(y_pred[mask] == 1)), 5)
        metrics["slice_recalls"] = slice_recalls

    return metrics


def benchmark_latency_ms(
    predict_fn: Callable[[pd.DataFrame], np.ndarray],
    X_sample: pd.DataFrame,
    *,
    single_tx_iters: int = 200,
) -> dict[str, float]:
    """Measure batch per-tx and single-tx p50/p95/p99 inference latency in milliseconds."""
    # Warm-up
    _ = predict_fn(X_sample.iloc[: min(32, len(X_sample))])

    # Batch latency
    t0 = time.perf_counter()
    _ = predict_fn(X_sample)
    batch_ms = (time.perf_counter() - t0) * 1000.0
    batch_per_tx_ms = batch_ms / max(1, len(X_sample))

    # Single-transaction online scoring latency
    n_iter = min(single_tx_iters, len(X_sample))
    latencies: list[float] = []
    for i in range(n_iter):
        row = X_sample.iloc[i : i + 1]
        ts = time.perf_counter()
        _ = predict_fn(row)
        latencies.append((time.perf_counter() - ts) * 1000.0)

    arr = np.asarray(latencies, dtype=np.float64)
    return {
        "batch_total_ms": round(batch_ms, 3),
        "batch_per_tx_ms": round(batch_per_tx_ms, 4),
        "single_p50_ms": round(float(np.percentile(arr, 50)), 4),
        "single_p95_ms": round(float(np.percentile(arr, 95)), 4),
        "single_p99_ms": round(float(np.percentile(arr, 99)), 4),
    }


def calibrate_isotonic(y_val: np.ndarray, val_probs: np.ndarray, test_probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit isotonic calibration strictly on validation predictions (never on test)."""
    from sklearn.isotonic import IsotonicRegression

    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(val_probs, y_val)
    return iso.predict(val_probs), iso.predict(test_probs)

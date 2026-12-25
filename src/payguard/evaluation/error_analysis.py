"""Structured error analysis for False Positives and False Negatives."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def run_error_analysis(
    df_test: pd.DataFrame,
    X_test: pd.DataFrame,
    y_prob: np.ndarray,
    *,
    threshold: float,
) -> dict[str, Any]:
    """Summarize failure modes for FPs (customer friction) and FNs (missed fraud)."""
    y_true = df_test["is_fraud"].to_numpy(dtype=np.int64)
    y_pred = (np.asarray(y_prob) >= threshold).astype(np.int64)

    fp_mask = (y_true == 0) & (y_pred == 1)
    fn_mask = (y_true == 1) & (y_pred == 0)

    # Categorize False Positives
    fp_df = df_test.loc[fp_mask]
    fp_x = X_test.loc[fp_mask]
    fp_summary = {
        "count": int(fp_mask.sum()),
        "high_amount_gt_500": int((fp_df["amount"] > 500).sum()) if len(fp_df) else 0,
        "shared_device_prior": int((fp_x["device_unique_senders_total"] > 0).sum()) if "device_unique_senders_total" in fp_x.columns and len(fp_x) else 0,
        "cold_start_sender": int((fp_x["sender_prev_tx_count"] < 2).sum()) if "sender_prev_tx_count" in fp_x.columns and len(fp_x) else 0,
        "mean_amount": round(float(fp_df["amount"].mean()), 2) if len(fp_df) else 0.0,
        "top_categories": fp_df["merchant_category"].value_counts().head(4).to_dict() if len(fp_df) else {},
    }

    # Categorize False Negatives
    fn_df = df_test.loc[fn_mask]
    fn_summary = {
        "count": int(fn_mask.sum()),
        "by_fraud_pattern": fn_df["fraud_pattern"].value_counts().to_dict() if len(fn_df) else {},
        "mean_amount": round(float(fn_df["amount"].mean()), 2) if len(fn_df) else 0.0,
        "mean_predicted_prob": round(float(np.mean(y_prob[fn_mask])), 4) if fn_mask.any() else 0.0,
    }

    return {
        "threshold": round(float(threshold), 4),
        "false_positives": fp_summary,
        "false_negatives": fn_summary,
    }

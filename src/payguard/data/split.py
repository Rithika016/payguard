"""Leakage-free temporal train / validation / test splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TemporalSplit:
    """Strictly time-ordered dataset partitions."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_end: pd.Timestamp
    val_end: pd.Timestamp


def temporal_split(
    df: pd.DataFrame,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
    gap_hours: float = 0.0,
) -> TemporalSplit:
    """Split transactions chronologically with optional embargo/gap window.

    Random K-fold splitting leaks future behavioral baselines, shared-device
    edges, and ongoing fraud ring signatures into training. Chronological
    splitting ensures models are evaluated strictly on future transactions.
    """
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must be in (0, 1) and sum to < 1.")
    if "timestamp" not in df.columns:
        raise ValueError("DataFrame must contain a 'timestamp' column.")

    ordered = df.sort_values("timestamp", kind="mergesort").reset_index(drop=True)
    ts = ordered["timestamp"]
    t_min = ts.min()
    t_max = ts.max()
    total_span = t_max - t_min

    train_end = t_min + total_span * train_frac
    val_start = train_end + pd.Timedelta(hours=gap_hours)
    val_end = t_min + total_span * (train_frac + val_frac)
    test_start = val_end + pd.Timedelta(hours=gap_hours)

    train_df = ordered[ts <= train_end].copy().reset_index(drop=True)
    val_df = ordered[(ts > val_start) & (ts <= val_end)].copy().reset_index(drop=True)
    test_df = ordered[ts > test_start].copy().reset_index(drop=True)

    if train_df.empty or val_df.empty or test_df.empty:
        raise ValueError("Temporal split produced an empty partition; reduce gap_hours or adjust fractions.")

    return TemporalSplit(
        train=train_df,
        val=val_df,
        test=test_df,
        train_end=train_end,
        val_end=val_end,
    )


def assert_no_temporal_leakage(split: TemporalSplit) -> None:
    """Verify strict chronological ordering across split boundaries."""
    assert split.train["timestamp"].max() <= split.val["timestamp"].min(), (
        "Temporal leakage: train contains timestamps after validation start."
    )
    assert split.val["timestamp"].max() <= split.test["timestamp"].min(), (
        "Temporal leakage: validation contains timestamps after test start."
    )

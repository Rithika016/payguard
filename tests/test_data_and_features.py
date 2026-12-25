"""Tests for synthetic dataset generation, temporal splitting, and causal features."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from payguard.data.generator import GeneratorConfig, generate_transactions
from payguard.data.schema import RAW_REQUIRED_COLUMNS
from payguard.data.split import assert_no_temporal_leakage, temporal_split
from payguard.features.pipeline import CausalFeatureExtractor, get_feature_columns


def test_generator_is_deterministic_and_complete() -> None:
    cfg = GeneratorConfig(seed=7, n_accounts=200, n_merchants=40, n_days=14, legit_tx_per_day=120)
    df1 = generate_transactions(cfg)
    df2 = generate_transactions(cfg)

    assert list(df1.columns) == list(RAW_REQUIRED_COLUMNS)
    assert df1["timestamp"].is_monotonic_increasing
    assert df1.equals(df2)

    patterns = set(df1["fraud_pattern"].unique())
    assert {"legit", "isolated_ato", "smurfing_fanout", "mule_chain", "shared_device_ring"}.issubset(patterns)


def test_temporal_split_enforces_chronological_order_and_gap() -> None:
    cfg = GeneratorConfig(seed=42, n_accounts=200, n_merchants=40, n_days=20, legit_tx_per_day=100)
    df = generate_transactions(cfg)
    split = temporal_split(df, train_frac=0.6, val_frac=0.2, gap_hours=4.0)

    assert_no_temporal_leakage(split)
    assert (split.val["timestamp"].min() - split.train["timestamp"].max()) >= pd.Timedelta(hours=4)
    assert (split.test["timestamp"].min() - split.val["timestamp"].max()) >= pd.Timedelta(hours=4)


def test_causal_features_do_not_leak_future_transactions() -> None:
    t0 = datetime(2026, 1, 1, 10, 0, tzinfo=timezone.utc)
    base_tx = dict(
        timestamp=t0,
        sender_id="ACC_A",
        receiver_id="MER_1",
        amount=100.0,
        channel="mobile",
        merchant_category="retail",
        device_id="DEV_SHARED",
        ip_address="10.0.0.1",
    )

    ext_only = CausalFeatureExtractor()
    f_before = ext_only.extract_one(**base_tx, commit_state=True)

    # Future coordinated events on the same device/sender must NOT affect past features
    ext_with_future = CausalFeatureExtractor()
    f_same_tx = ext_with_future.extract_one(**base_tx, commit_state=True)
    for k in range(5):
        ext_with_future.extract_one(
            timestamp=t0 + timedelta(minutes=10 + k),
            sender_id=f"ACC_MULE_{k}",
            receiver_id="MER_1",
            amount=300.0,
            channel="api",
            merchant_category="crypto",
            device_id="DEV_SHARED",
            ip_address="10.0.0.1",
            commit_state=True,
        )

    assert f_before == f_same_tx
    assert f_before["device_unique_senders_total"] == 0.0

    # Subsequent tx on DEV_SHARED sees the 6 prior unique senders (ACC_A + 5 mules)
    f_after = ext_with_future.extract_one(
        timestamp=t0 + timedelta(minutes=30),
        sender_id="ACC_NEW",
        receiver_id="MER_1",
        amount=200.0,
        channel="web",
        merchant_category="crypto",
        device_id="DEV_SHARED",
        ip_address="10.0.0.1",
        commit_state=False,
    )
    assert f_after["device_unique_senders_total"] == 6.0


def test_transform_stream_rejects_unsorted_timestamps() -> None:
    t0 = datetime(2026, 1, 2, tzinfo=timezone.utc)
    t1 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    df = pd.DataFrame(
        [
            dict(
                tx_id="TX_1", timestamp=t0, sender_id="A", receiver_id="B",
                amount=10.0, channel="web", merchant_category="retail",
                device_id="D1", ip_address="10.0.0.1",
            ),
            dict(
                tx_id="TX_2", timestamp=t1, sender_id="B", receiver_id="C",
                amount=20.0, channel="web", merchant_category="retail",
                device_id="D2", ip_address="10.0.0.2",
            ),
        ]
    )
    with pytest.raises(ValueError, match="sorted"):
        CausalFeatureExtractor().transform_stream(df)


def test_feature_set_ablation_sizes() -> None:
    base = get_feature_columns("base")
    vel = get_feature_columns("tabular_velocity")
    graph = get_feature_columns("tabular_velocity_graph")
    assert len(base) < len(vel) < len(graph)
    assert set(base).issubset(vel)
    assert set(vel).issubset(graph)

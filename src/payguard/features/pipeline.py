"""Causal, zero-leakage feature engineering shared by training and live inference.

Key engineering principle: **Eliminate training-serving skew.**
The exact same `CausalFeatureExtractor` updates its rolling state one
transaction at a time in chronological order during training, evaluation, and
live FastAPI scoring. At transaction t, features depend strictly on events
with timestamp <= t (strictly prior state, zero future edges, zero labels).
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Literal

import numpy as np
import pandas as pd

from payguard.data.schema import CHANNELS, MERCHANT_CATEGORIES

FeatureSet = Literal["base", "tabular_velocity", "tabular_velocity_graph"]

CHANNEL_INDEX = {c: i for i, c in enumerate(CHANNELS)}
CATEGORY_INDEX = {c: i for i, c in enumerate(MERCHANT_CATEGORIES)}

BASE_FEATURE_COLUMNS: list[str] = (
    [
        "amount",
        "log_amount",
        "hour_sin",
        "hour_cos",
        "day_of_week",
        "is_night",
    ]
    + [f"ch_{c}" for c in CHANNELS]
    + [f"cat_{c}" for c in MERCHANT_CATEGORIES]
)

VELOCITY_FEATURE_COLUMNS: list[str] = [
    "sender_tx_count_1h",
    "sender_tx_count_24h",
    "sender_tx_sum_24h",
    "sender_secs_since_last_tx",
    "sender_amt_zscore",
    "sender_prev_tx_count",
    "is_new_device_for_sender",
    "is_new_ip_for_sender",
    "is_new_receiver_for_sender",
    "receiver_tx_count_1h",
    "receiver_tx_count_24h",
    "receiver_unique_senders_24h",
]

GRAPH_FEATURE_COLUMNS: list[str] = [
    "sender_out_degree_total",
    "sender_in_degree_total",
    "receiver_in_degree_total",
    "receiver_out_degree_total",
    "sender_unique_receivers_24h",
    "sender_in_out_amt_ratio_2h",
    "sender_secs_since_last_inbound",
    "device_unique_senders_total",
    "ip_unique_senders_total",
    "device_unique_senders_24h",
    "ip_unique_senders_24h",
    "is_reciprocal_pair",
    "sender_receiver_pair_count",
    "receiver_unique_devices_24h",
    "sender_component_size",
    "shared_component_flag",
]

ALL_FEATURE_COLUMNS: list[str] = (
    BASE_FEATURE_COLUMNS + VELOCITY_FEATURE_COLUMNS + GRAPH_FEATURE_COLUMNS
)


def get_feature_columns(feature_set: FeatureSet) -> list[str]:
    """Return ordered feature column names for a given ablation setting."""
    if feature_set == "base":
        return list(BASE_FEATURE_COLUMNS)
    if feature_set == "tabular_velocity":
        return list(BASE_FEATURE_COLUMNS + VELOCITY_FEATURE_COLUMNS)
    if feature_set == "tabular_velocity_graph":
        return list(ALL_FEATURE_COLUMNS)
    raise ValueError(f"Unknown feature_set: {feature_set}")


class _UnionFind:
    """Lightweight Disjoint Set Union (DSU) for online connected-component sizing."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.size: dict[str, int] = {}

    def _ensure(self, node: str) -> None:
        if node not in self.parent:
            self.parent[node] = node
            self.size[node] = 1

    def find(self, node: str) -> str:
        self._ensure(node)
        root = node
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[node] != root:
            nxt = self.parent[node]
            self.parent[node] = root
            node = nxt
        return root

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]

    def component_size(self, node: str) -> int:
        if node not in self.parent:
            return 1
        return self.size[self.find(node)]


@dataclass
class _AccountStats:
    """Running causal statistics for an account (Welford online variance)."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0
    last_ts: float | None = None
    last_inbound_ts: float | None = None
    devices: set[str] = field(default_factory=set)
    ips: set[str] = field(default_factory=set)
    receivers: set[str] = field(default_factory=set)

    def update_send(self, amount: float, ts_sec: float, device: str, ip: str, receiver: str) -> None:
        self.count += 1
        delta = amount - self.mean
        self.mean += delta / self.count
        delta2 = amount - self.mean
        self.m2 += delta * delta2
        self.last_ts = ts_sec
        self.devices.add(device)
        self.ips.add(ip)
        self.receivers.add(receiver)

    def std(self) -> float:
        if self.count < 2:
            return 0.0
        return math.sqrt(self.m2 / (self.count - 1))


_ONE_HOUR = 3600.0
_TWO_HOURS = 7200.0
_ONE_DAY = 86400.0
_SEVEN_DAYS = 604800.0


def _prune_deque(q: deque, cutoff: float) -> None:
    while q and q[0][0] < cutoff:
        q.popleft()


class CausalFeatureExtractor:
    """Stateful online feature extractor preserving strict causal ordering.

    Usage:
        extractor = CausalFeatureExtractor()
        X_train = extractor.transform_stream(train_df)
        # Continue updating state strictly forward in time:
        X_val = extractor.transform_stream(val_df)
        X_test = extractor.transform_stream(test_df)
    """

    def __init__(self) -> None:
        self._acc: dict[str, _AccountStats] = defaultdict(_AccountStats)

        # Rolling event windows: (ts_sec, ...)
        self._sender_events_24h: dict[str, deque[tuple[float, float, str]]] = defaultdict(deque)
        self._sender_inbound_2h: dict[str, deque[tuple[float, float]]] = defaultdict(deque)
        self._receiver_events_24h: dict[str, deque[tuple[float, str, str]]] = defaultdict(deque)
        self._device_events_24h: dict[str, deque[tuple[float, str]]] = defaultdict(deque)
        self._ip_events_24h: dict[str, deque[tuple[float, str]]] = defaultdict(deque)

        # Historical graph structures (strictly prior events, zero labels)
        self._out_neighbors: dict[str, set[str]] = defaultdict(set)
        self._in_neighbors: dict[str, set[str]] = defaultdict(set)
        self._device_senders_all: dict[str, set[str]] = defaultdict(set)
        self._ip_senders_all: dict[str, set[str]] = defaultdict(set)
        self._pair_counts: dict[tuple[str, str], int] = defaultdict(int)
        self._dsu = _UnionFind()

    @staticmethod
    def _to_epoch_seconds(ts: datetime | pd.Timestamp | str) -> float:
        if isinstance(ts, pd.Timestamp):
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            return float(ts.timestamp())
        if isinstance(ts, datetime):
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            return float(ts.timestamp())
        parsed = pd.to_datetime(ts, utc=True)
        return float(parsed.timestamp())

    def extract_one(
        self,
        *,
        timestamp: datetime | pd.Timestamp | str,
        sender_id: str,
        receiver_id: str,
        amount: float,
        channel: str,
        merchant_category: str,
        device_id: str,
        ip_address: str,
        commit_state: bool = True,
    ) -> dict[str, float]:
        """Compute causal features for a single transaction and optionally update state."""
        ts_sec = self._to_epoch_seconds(timestamp)
        dt = datetime.fromtimestamp(ts_sec, tz=timezone.utc)
        hour = dt.hour + dt.minute / 60.0
        hour_sin = math.sin(2.0 * math.pi * hour / 24.0)
        hour_cos = math.cos(2.0 * math.pi * hour / 24.0)
        day_of_week = float(dt.weekday())
        is_night = 1.0 if (dt.hour < 6 or dt.hour >= 22) else 0.0
        amt = float(max(0.01, amount))
        log_amt = math.log1p(amt)

        # Prune rolling windows strictly relative to current tx timestamp
        cut_24h = ts_sec - _ONE_DAY
        cut_1h = ts_sec - _ONE_HOUR
        cut_2h = ts_sec - _TWO_HOURS

        s_ev = self._sender_events_24h[sender_id]
        _prune_deque(s_ev, cut_24h)
        s_in = self._sender_inbound_2h[sender_id]
        _prune_deque(s_in, cut_2h)
        r_ev = self._receiver_events_24h[receiver_id]
        _prune_deque(r_ev, cut_24h)
        d_ev = self._device_events_24h[device_id]
        _prune_deque(d_ev, cut_24h)
        ip_ev = self._ip_events_24h[ip_address]
        _prune_deque(ip_ev, cut_24h)

        # Sender velocity & behavioral history
        s_stats = self._acc[sender_id]
        s_cnt_24h = len(s_ev)
        s_cnt_1h = sum(1 for e in s_ev if e[0] >= cut_1h)
        s_sum_24h = sum(e[1] for e in s_ev)
        s_secs_since_last = (
            min(_SEVEN_DAYS, max(0.0, ts_sec - s_stats.last_ts))
            if s_stats.last_ts is not None
            else _SEVEN_DAYS
        )
        s_std = s_stats.std()
        if s_stats.count >= 2 and s_std > 1e-6:
            s_zscore = (amt - s_stats.mean) / s_std
        elif s_stats.count >= 1:
            s_zscore = (amt - s_stats.mean) / max(10.0, s_stats.mean * 0.5)
        else:
            s_zscore = 0.0

        is_new_dev = 1.0 if device_id not in s_stats.devices else 0.0
        is_new_ip = 1.0 if ip_address not in s_stats.ips else 0.0
        is_new_recv = 1.0 if receiver_id not in s_stats.receivers else 0.0

        # Receiver velocity
        r_cnt_24h = len(r_ev)
        r_cnt_1h = sum(1 for e in r_ev if e[0] >= cut_1h)
        r_uniq_senders_24h = len({e[1] for e in r_ev})

        # Graph-derived causal features
        s_out_deg = len(self._out_neighbors[sender_id])
        s_in_deg = len(self._in_neighbors[sender_id])
        r_in_deg = len(self._in_neighbors[receiver_id])
        r_out_deg = len(self._out_neighbors[receiver_id])
        s_uniq_recv_24h = len({e[2] for e in s_ev})

        inbound_amt_2h = sum(e[1] for e in s_in)
        in_out_ratio_2h = min(5.0, inbound_amt_2h / max(1.0, amt))
        s_secs_since_inbound = (
            min(_SEVEN_DAYS, max(0.0, ts_sec - s_stats.last_inbound_ts))
            if s_stats.last_inbound_ts is not None
            else _SEVEN_DAYS
        )

        # Unique senders sharing this device / IP (strictly prior + current check)
        dev_prior = self._device_senders_all[device_id]
        ip_prior = self._ip_senders_all[ip_address]
        dev_uniq_all = len(dev_prior) + (0 if sender_id in dev_prior else 0)
        ip_uniq_all = len(ip_prior) + (0 if sender_id in ip_prior else 0)
        dev_uniq_24h = len({e[1] for e in d_ev})
        ip_uniq_24h = len({e[1] for e in ip_ev})

        is_reciprocal = 1.0 if sender_id in self._out_neighbors[receiver_id] else 0.0
        pair_count = float(self._pair_counts.get((sender_id, receiver_id), 0))
        r_uniq_dev_24h = len({e[2] for e in r_ev})

        comp_size = float(self._dsu.component_size(sender_id))
        shared_comp = 1.0 if self._dsu.find(sender_id) == self._dsu.find(receiver_id) else 0.0

        feats: dict[str, float] = {
            "amount": amt,
            "log_amount": log_amt,
            "hour_sin": hour_sin,
            "hour_cos": hour_cos,
            "day_of_week": day_of_week,
            "is_night": is_night,
        }
        for c in CHANNELS:
            feats[f"ch_{c}"] = 1.0 if channel == c else 0.0
        for cat in MERCHANT_CATEGORIES:
            feats[f"cat_{cat}"] = 1.0 if merchant_category == cat else 0.0

        feats.update(
            {
                "sender_tx_count_1h": float(s_cnt_1h),
                "sender_tx_count_24h": float(s_cnt_24h),
                "sender_tx_sum_24h": float(s_sum_24h),
                "sender_secs_since_last_tx": float(s_secs_since_last),
                "sender_amt_zscore": float(max(-10.0, min(20.0, s_zscore))),
                "sender_prev_tx_count": float(s_stats.count),
                "is_new_device_for_sender": is_new_dev,
                "is_new_ip_for_sender": is_new_ip,
                "is_new_receiver_for_sender": is_new_recv,
                "receiver_tx_count_1h": float(r_cnt_1h),
                "receiver_tx_count_24h": float(r_cnt_24h),
                "receiver_unique_senders_24h": float(r_uniq_senders_24h),
                "sender_out_degree_total": float(s_out_deg),
                "sender_in_degree_total": float(s_in_deg),
                "receiver_in_degree_total": float(r_in_deg),
                "receiver_out_degree_total": float(r_out_deg),
                "sender_unique_receivers_24h": float(s_uniq_recv_24h),
                "sender_in_out_amt_ratio_2h": float(in_out_ratio_2h),
                "sender_secs_since_last_inbound": float(s_secs_since_inbound),
                "device_unique_senders_total": float(dev_uniq_all),
                "ip_unique_senders_total": float(ip_uniq_all),
                "device_unique_senders_24h": float(dev_uniq_24h),
                "ip_unique_senders_24h": float(ip_uniq_24h),
                "is_reciprocal_pair": is_reciprocal,
                "sender_receiver_pair_count": pair_count,
                "receiver_unique_devices_24h": float(r_uniq_dev_24h),
                "sender_component_size": comp_size,
                "shared_component_flag": shared_comp,
            }
        )

        if commit_state:
            s_stats.update_send(amt, ts_sec, device_id, ip_address, receiver_id)
            r_stats = self._acc[receiver_id]
            r_stats.last_inbound_ts = ts_sec

            s_ev.append((ts_sec, amt, receiver_id))
            self._sender_inbound_2h[receiver_id].append((ts_sec, amt))
            r_ev.append((ts_sec, sender_id, device_id))
            d_ev.append((ts_sec, sender_id))
            ip_ev.append((ts_sec, sender_id))

            self._out_neighbors[sender_id].add(receiver_id)
            self._in_neighbors[receiver_id].add(sender_id)
            dev_prior.add(sender_id)
            ip_prior.add(sender_id)
            self._pair_counts[(sender_id, receiver_id)] += 1
            self._dsu.union(sender_id, receiver_id)

        return feats

    def transform_stream(self, df: pd.DataFrame, *, commit_state: bool = True) -> pd.DataFrame:
        """Transform a chronologically ordered DataFrame into a feature DataFrame."""
        if not df["timestamp"].is_monotonic_increasing:
            raise ValueError("DataFrame must be sorted by 'timestamp' ascending to prevent leakage.")

        records = [
            self.extract_one(
                timestamp=row.timestamp,
                sender_id=row.sender_id,
                receiver_id=row.receiver_id,
                amount=row.amount,
                channel=row.channel,
                merchant_category=row.merchant_category,
                device_id=row.device_id,
                ip_address=row.ip_address,
                commit_state=commit_state,
            )
            for row in df.itertuples(index=False)
        ]
        return pd.DataFrame.from_records(records, columns=ALL_FEATURE_COLUMNS, index=df.index)

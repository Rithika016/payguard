"""Canonical column definitions and data contracts for PayGuard."""

from __future__ import annotations

RAW_REQUIRED_COLUMNS: tuple[str, ...] = (
    "tx_id",
    "timestamp",
    "sender_id",
    "receiver_id",
    "amount",
    "currency",
    "channel",
    "merchant_category",
    "device_id",
    "ip_address",
    "is_fraud",
    "fraud_pattern",
    "ring_id",
)

CHANNELS: tuple[str, ...] = ("web", "mobile", "api", "pos")
MERCHANT_CATEGORIES: tuple[str, ...] = (
    "retail",
    "groceries",
    "travel",
    "crypto",
    "p2p",
    "electronics",
    "utilities",
    "gaming",
)

FRAUD_PATTERNS: tuple[str, ...] = (
    "legit",
    "isolated_ato",
    "smurfing_fanout",
    "mule_chain",
    "shared_device_ring",
)

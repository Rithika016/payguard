"""Deterministic synthetic financial transaction graph generator.

Generates realistic P2P and merchant payment streams with:
- Normal user behavior (home device/IP, preferred categories, log-normal amounts)
- Hard legitimate negatives (payroll/bill fan-out, household shared devices,
  occasional legitimate high-value travel/electronics purchases)
- Isolated opportunistic fraud (account takeover / single anomalous tx)
- Coordinated graph-structured fraud rings:
  1. smurfing_fanout: one compromised/feeder account disperses small amounts
     to multiple mules in a short window.
  2. mule_chain: rapid multi-hop layering (A -> B -> C -> D) preserving ~92-97%
     of amount per hop.
  3. shared_device_ring: multiple accounts share a small pool of attacker
     devices/IPs and funnel funds to a colluding receiver/merchant.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from payguard.data.schema import CHANNELS, MERCHANT_CATEGORIES


@dataclass(frozen=True)
class GeneratorConfig:
    """Parameters controlling dataset scale, imbalance, and fraud patterns."""

    seed: int = 42
    n_accounts: int = 1200
    n_merchants: int = 180
    n_days: int = 60
    legit_tx_per_day: int = 420
    n_ato_events: int = 160
    n_smurfing_rings: int = 32
    n_mule_chains: int = 36
    n_shared_device_rings: int = 30
    start_time: datetime = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _make_ip(rng: np.random.Generator, subnet: int | None = None) -> str:
    s = int(rng.integers(1, 250)) if subnet is None else subnet
    return f"10.{s}.{int(rng.integers(0, 255))}.{int(rng.integers(1, 254))}"


def generate_transactions(config: GeneratorConfig | None = None) -> pd.DataFrame:
    """Generate a reproducible, temporally ordered transaction DataFrame."""
    cfg = config or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)

    account_ids = [f"ACC_{i:05d}" for i in range(cfg.n_accounts)]
    merchant_ids = [f"MER_{i:04d}" for i in range(cfg.n_merchants)]
    all_receivers = account_ids + merchant_ids

    # Account-level behavioral baselines
    account_base_log_amt = rng.normal(loc=4.2, scale=0.75, size=cfg.n_accounts)
    account_home_device = [f"DEV_{i:05d}" for i in range(cfg.n_accounts)]
    account_home_ip = [_make_ip(rng) for _ in range(cfg.n_accounts)]
    account_pref_cat = rng.choice(MERCHANT_CATEGORIES, size=cfg.n_accounts)
    account_pref_ch = rng.choice(CHANNELS, size=cfg.n_accounts, p=[0.30, 0.45, 0.10, 0.15])

    # Hard negative 1: ~3% of households share a device & IP legitimately
    for i in range(0, int(cfg.n_accounts * 0.03), 2):
        if i + 1 < cfg.n_accounts:
            account_home_device[i + 1] = account_home_device[i]
            account_home_ip[i + 1] = account_home_ip[i]

    # Hard negative 2: a few legitimate payroll/bill-pay sender accounts
    payroll_accounts = set(rng.choice(cfg.n_accounts, size=max(4, cfg.n_accounts // 200), replace=False))

    # Build a small pool of frequent legitimate counterparties per account
    fav_receivers: list[list[str]] = []
    for _ in range(cfg.n_accounts):
        k = int(rng.integers(3, 9))
        fav_receivers.append(list(rng.choice(all_receivers, size=k, replace=False)))

    rows: list[dict] = []
    tx_counter = 0

    def add_tx(
        ts: datetime,
        sender: str,
        receiver: str,
        amount: float,
        channel: str,
        category: str,
        device_id: str,
        ip_address: str,
        is_fraud: int,
        fraud_pattern: str,
        ring_id: str,
    ) -> None:
        nonlocal tx_counter
        tx_counter += 1
        rows.append(
            {
                "tx_id": f"TX_{tx_counter:07d}",
                "timestamp": ts,
                "sender_id": sender,
                "receiver_id": receiver,
                "amount": round(float(max(1.0, amount)), 2),
                "currency": "USD",
                "channel": channel,
                "merchant_category": category,
                "device_id": device_id,
                "ip_address": ip_address,
                "is_fraud": int(is_fraud),
                "fraud_pattern": fraud_pattern,
                "ring_id": ring_id,
            }
        )

    # 1. Generate legitimate baseline traffic with mild temporal drift
    for day in range(cfg.n_days):
        drift_mult = 1.0 + 0.002 * day  # subtle inflation / volume drift
        n_day_tx = int(cfg.legit_tx_per_day * (1.0 + 0.05 * np.sin(2 * np.pi * day / 7.0)))
        for _ in range(n_day_tx):
            s_idx = int(rng.integers(0, cfg.n_accounts))
            sender = account_ids[s_idx]

            # Mild time-of-day pattern (peaks during daytime UTC hours)
            hour = int(np.clip(rng.normal(14, 5), 0, 23))
            minute = int(rng.integers(0, 60))
            second = int(rng.integers(0, 60))
            ts = cfg.start_time + timedelta(days=day, hours=hour, minutes=minute, seconds=second)

            if rng.random() < 0.78:
                receiver = str(rng.choice(fav_receivers[s_idx]))
            else:
                receiver = str(rng.choice(all_receivers))
            if receiver == sender:
                receiver = merchant_ids[int(rng.integers(0, cfg.n_merchants))]

            # Occasional legitimate high-value purchase (hard negative)
            if rng.random() < 0.025:
                amt = np.exp(account_base_log_amt[s_idx] + rng.uniform(1.6, 2.5)) * drift_mult
                cat = str(rng.choice(["travel", "electronics"]))
            elif s_idx in payroll_accounts and rng.random() < 0.65:
                # Legitimate fan-out payroll disbursement
                amt = np.exp(rng.normal(5.8, 0.3)) * drift_mult
                cat = "p2p"
            else:
                amt = np.exp(account_base_log_amt[s_idx] + rng.normal(0.0, 0.55)) * drift_mult
                cat = str(account_pref_cat[s_idx]) if rng.random() < 0.65 else str(rng.choice(MERCHANT_CATEGORIES))

            # Occasional legitimate new device/IP (travel or phone upgrade)
            if rng.random() < 0.04:
                dev = f"DEV_TMP_{int(rng.integers(0, 5000)):05d}"
                ip = _make_ip(rng)
            else:
                dev = account_home_device[s_idx]
                ip = account_home_ip[s_idx]

            ch = str(account_pref_ch[s_idx]) if rng.random() < 0.75 else str(rng.choice(CHANNELS))
            add_tx(ts, sender, receiver, amt, ch, cat, dev, ip, 0, "legit", "NONE")

    # 2. Isolated Account Takeover (ATO) — single anomalous tx, easy for tabular+velocity
    for idx in range(cfg.n_ato_events):
        s_idx = int(rng.integers(0, cfg.n_accounts))
        day = int(rng.integers(0, cfg.n_days))
        hour = int(rng.choice([0, 1, 2, 3, 4, 22, 23]))
        ts = cfg.start_time + timedelta(
            days=day,
            hours=hour,
            minutes=int(rng.integers(0, 60)),
            seconds=int(rng.integers(0, 60)),
        )
        amt = np.exp(account_base_log_amt[s_idx] + rng.uniform(2.0, 3.3))
        receiver = merchant_ids[int(rng.integers(0, cfg.n_merchants))]
        dev = f"DEV_ATK_{idx:05d}"
        ip = _make_ip(rng, subnet=int(rng.integers(200, 250)))
        add_tx(
            ts,
            account_ids[s_idx],
            receiver,
            amt,
            "web",
            str(rng.choice(["crypto", "electronics", "gaming"])),
            dev,
            ip,
            1,
            "isolated_ato",
            f"ATO_{idx:04d}",
        )

    # 3. Coordinated Fraud Pattern A: Smurfing Fan-Out
    for r in range(cfg.n_smurfing_rings):
        ring_id = f"SMURF_{r:04d}"
        day = int(rng.integers(1, cfg.n_days))
        base_ts = cfg.start_time + timedelta(
            days=day,
            hours=int(rng.integers(0, 22)),
            minutes=int(rng.integers(0, 60)),
        )
        feeder_idx = int(rng.integers(0, cfg.n_accounts))
        feeder = account_ids[feeder_idx]
        n_mules = int(rng.integers(4, 9))
        mule_idxs = [int(i) for i in rng.choice(cfg.n_accounts, size=n_mules, replace=False) if i != feeder_idx]
        shared_dev = f"DEV_SMF_{r:04d}"
        shared_ip = _make_ip(rng, subnet=180 + (r % 20))

        for k, m_idx in enumerate(mule_idxs):
            ts = base_ts + timedelta(minutes=int(k * rng.integers(3, 15)))
            # Intentionally moderate amounts to evade simple high-amount rules
            amt = float(rng.uniform(180.0, 480.0))
            add_tx(
                ts,
                feeder,
                account_ids[m_idx],
                amt,
                "api" if rng.random() < 0.5 else "mobile",
                "p2p",
                shared_dev if rng.random() < 0.7 else account_home_device[feeder_idx],
                shared_ip if rng.random() < 0.7 else account_home_ip[feeder_idx],
                1,
                "smurfing_fanout",
                ring_id,
            )

    # 4. Coordinated Fraud Pattern B: Mule Layering Chains (A -> B -> C -> D -> E)
    for r in range(cfg.n_mule_chains):
        ring_id = f"CHAIN_{r:04d}"
        day = int(rng.integers(1, cfg.n_days))
        ts = cfg.start_time + timedelta(
            days=day,
            hours=int(rng.integers(0, 20)),
            minutes=int(rng.integers(0, 60)),
        )
        chain_len = int(rng.integers(4, 7))
        nodes = [account_ids[int(i)] for i in rng.choice(cfg.n_accounts, size=chain_len, replace=False)]
        amt = float(rng.uniform(220.0, 950.0))
        exit_merchant = merchant_ids[int(rng.integers(0, cfg.n_merchants))]

        for hop in range(len(nodes)):
            sender = nodes[hop]
            receiver = nodes[hop + 1] if hop + 1 < len(nodes) else exit_merchant
            cat = "p2p" if hop + 1 < len(nodes) else "crypto"
            s_idx = int(sender.split("_")[1])
            dev = f"DEV_CHN_{r:04d}" if rng.random() < 0.45 else account_home_device[s_idx]
            ip = _make_ip(rng, subnet=160 + (r % 15)) if rng.random() < 0.45 else account_home_ip[s_idx]
            add_tx(ts, sender, receiver, amt, "mobile", cat, dev, ip, 1, "mule_chain", ring_id)
            ts = ts + timedelta(minutes=int(rng.integers(4, 28)))
            amt *= float(rng.uniform(0.92, 0.97))

    # 5. Coordinated Fraud Pattern C: Shared-Device / Colluding-Receiver Ring
    for r in range(cfg.n_shared_device_rings):
        ring_id = f"SHDEV_{r:04d}"
        day = int(rng.integers(1, cfg.n_days))
        base_ts = cfg.start_time + timedelta(
            days=day,
            hours=int(rng.integers(0, 21)),
            minutes=int(rng.integers(0, 60)),
        )
        n_members = int(rng.integers(4, 7))
        members = [account_ids[int(i)] for i in rng.choice(cfg.n_accounts, size=n_members, replace=False)]
        colluding_receiver = merchant_ids[int(rng.integers(0, cfg.n_merchants))]
        shared_dev = f"DEV_RNG_{r:04d}"
        shared_ip = _make_ip(rng, subnet=140 + (r % 20))

        for k, sender in enumerate(members):
            # Each ring account sends 1-2 moderate transfers over a few hours
            for rep in range(int(rng.integers(1, 3))):
                ts = base_ts + timedelta(minutes=int(k * 20 + rep * rng.integers(30, 120)))
                amt = float(rng.uniform(95.0, 420.0))
                add_tx(
                    ts,
                    sender,
                    colluding_receiver,
                    amt,
                    str(rng.choice(["web", "mobile"])),
                    str(rng.choice(["electronics", "crypto", "gaming"])),
                    shared_dev,
                    shared_ip,
                    1,
                    "shared_device_ring",
                    ring_id,
                )

    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.sort_values(["timestamp", "tx_id"], kind="mergesort").reset_index(drop=True)
    return df

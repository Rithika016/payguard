"""Lightweight in-process monitoring + Prometheus exposition helper."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass
class MonitoringState:
    """Tracks request counts, decisions, latency percentiles, and score drift."""

    total_scored: int = 0
    decision_counts: dict[str, int] = field(
        default_factory=lambda: {"APPROVE": 0, "REVIEW": 0, "BLOCK": 0}
    )
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=1000))
    recent_probs: deque[float] = field(default_factory=lambda: deque(maxlen=1000))

    def record(self, *, decision: str, latency_ms: float, prob: float) -> None:
        self.total_scored += 1
        self.decision_counts[decision] = self.decision_counts.get(decision, 0) + 1
        self.latencies_ms.append(float(latency_ms))
        self.recent_probs.append(float(prob))

    def snapshot(self) -> dict:
        if self.latencies_ms:
            lat = np.asarray(self.latencies_ms, dtype=np.float64)
            lat_stats = {
                "p50_ms": round(float(np.percentile(lat, 50)), 4),
                "p95_ms": round(float(np.percentile(lat, 95)), 4),
                "p99_ms": round(float(np.percentile(lat, 99)), 4),
            }
        else:
            lat_stats = {"p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0}

        if self.recent_probs:
            pr = np.asarray(self.recent_probs, dtype=np.float64)
            prob_stats = {
                "mean": round(float(np.mean(pr)), 5),
                "high_risk_rate": round(float(np.mean(pr >= 0.5)), 5),
            }
        else:
            prob_stats = {"mean": 0.0, "high_risk_rate": 0.0}

        return {
            "total_scored": self.total_scored,
            "decisions": dict(self.decision_counts),
            "latency": lat_stats,
            "score_distribution": prob_stats,
        }

    def render_prometheus_text(self) -> str:
        """Render Prometheus exposition format without requiring external daemon."""
        snap = self.snapshot()
        lines = [
            "# HELP payguard_predictions_total Total transactions scored by decision.",
            "# TYPE payguard_predictions_total counter",
        ]
        for dec, cnt in snap["decisions"].items():
            lines.append(f'payguard_predictions_total{{decision="{dec}"}} {cnt}')
        lines.extend(
            [
                "# HELP payguard_latency_p95_ms Recent p95 scoring latency in milliseconds.",
                "# TYPE payguard_latency_p95_ms gauge",
                f'payguard_latency_p95_ms {snap["latency"]["p95_ms"]}',
                "# HELP payguard_score_mean Recent mean predicted fraud probability (drift proxy).",
                "# TYPE payguard_score_mean gauge",
                f'payguard_score_mean {snap["score_distribution"]["mean"]}',
            ]
        )
        return "\n".join(lines) + "\n"

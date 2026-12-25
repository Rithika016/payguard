"""Tests for calibration metrics, FastAPI endpoints, validation, and monitoring."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from payguard.api.main import create_app
from payguard.config import Settings
from payguard.evaluation.metrics import expected_calibration_error
from payguard.features.pipeline import get_feature_columns
from payguard.models.registry import ModelMetadata


class _StubModel:
    """Deterministic stub model for testing API contracts without external ML deps."""

    def __init__(self, prob: float) -> None:
        self.prob = prob

    def predict_proba(self, X):
        p = np.full(len(X), self.prob, dtype=np.float64)
        return np.column_stack([1.0 - p, p])


def test_expected_calibration_error_bounds() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_perfect = np.array([0.0, 0.0, 1.0, 1.0])
    y_bad = np.array([1.0, 1.0, 0.0, 0.0])

    assert expected_calibration_error(y_true, y_perfect) == 0.0
    assert expected_calibration_error(y_true, y_bad) == 1.0


def test_api_health_validation_scoring_and_monitoring(tmp_path: Path) -> None:
    cfg = Settings(
        database_url=f"sqlite:///{tmp_path / 'test_payguard.db'}",
        artifacts_dir=tmp_path / "artifacts",
        reports_dir=tmp_path / "reports",
    )
    app = create_app(cfg)
    client = TestClient(app)

    # Without a loaded model, /health works and /score returns 503
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["active_model"] is None

    payload = {
        "tx_id": "TX_TEST_1",
        "timestamp": datetime(2026, 2, 1, 12, 0, tzinfo=timezone.utc).isoformat(),
        "sender_id": "ACC_001",
        "receiver_id": "MER_001",
        "amount": 320.0,
        "currency": "usd",
        "channel": "mobile",
        "merchant_category": "crypto",
        "device_id": "DEV_001",
        "ip_address": "10.1.2.3",
        "include_explanation": False,
    }
    assert client.post("/api/v1/score", json=payload).status_code == 503

    # Attach stub model in-memory
    meta = ModelMetadata(
        model_name="stub_xgb",
        version="v0.1.0",
        feature_set="tabular_velocity_graph",
        feature_columns=get_feature_columns("tabular_velocity_graph"),
        decision_threshold=0.5,
        val_pr_auc=0.90,
        test_pr_auc=0.88,
        created_at=datetime.now(timezone.utc).isoformat(),
        artifact_file="in_memory",
    )
    app.state.runtime.set_model_in_memory(_StubModel(prob=0.87), meta)

    # Input validation: self-transfer rejected
    bad_payload = dict(payload, receiver_id="ACC_001")
    assert client.post("/api/v1/score", json=bad_payload).status_code == 422

    # Valid scoring call
    r_score = client.post("/api/v1/score", json=payload)
    assert r_score.status_code == 200
    body = r_score.json()
    assert body["decision"] == "BLOCK"
    assert body["model_name"] == "stub_xgb"
    assert body["model_version"] == "v0.1.0"
    assert body["fraud_probability"] == 0.87

    # Monitoring & Prometheus exposition
    r_mon = client.get("/api/v1/monitoring")
    assert r_mon.status_code == 200
    assert r_mon.json()["total_scored"] == 1
    assert r_mon.json()["decisions"]["BLOCK"] == 1

    r_prom = client.get("/metrics")
    assert r_prom.status_code == 200
    assert "payguard_predictions_total" in r_prom.text

    # Audit log persistence
    r_preds = client.get("/api/v1/predictions")
    assert r_preds.status_code == 200
    assert len(r_preds.json()) == 1
    assert r_preds.json()[0]["tx_id"] == "TX_TEST_1"

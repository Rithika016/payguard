"""FastAPI real-time fraud scoring service for PayGuard."""

from __future__ import annotations

import json
import time
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import PlainTextResponse

from payguard.api.monitoring import MonitoringState
from payguard.api.schemas import (
    HealthResponse,
    ModelInfoResponse,
    ReasonCode,
    TransactionScoreRequest,
    TransactionScoreResponse,
)
from payguard.config import Settings, get_settings
from payguard.db.models import PredictionLog
from payguard.db.session import init_db
from payguard.evaluation.explainability import explain_single_prediction
from payguard.features.pipeline import CausalFeatureExtractor
from payguard.models.registry import LocalModelRegistry, ModelMetadata


class PayGuardRuntime:
    """In-memory runtime state holding active model, causal feature state, and DB session."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.registry = LocalModelRegistry(settings.artifacts_dir)
        self.extractor = CausalFeatureExtractor()
        self.monitoring = MonitoringState()
        self.engine, self.session_factory = init_db(settings.database_url)

        self.model: Any | None = None
        self.metadata: ModelMetadata | None = None
        self._try_load_active_model()

    def _try_load_active_model(self) -> None:
        try:
            self.model, self.metadata = self.registry.load_model(
                self.settings.active_model_name,
                self.settings.active_model_version,
            )
        except FileNotFoundError:
            self.model = None
            self.metadata = None

    def activate_model(self, model_name: str, version: str = "latest") -> ModelMetadata:
        model, meta = self.registry.load_model(model_name, version)
        self.model = model
        self.metadata = meta
        return meta

    def set_model_in_memory(self, model: Any, metadata: ModelMetadata) -> None:
        """Used by automated tests or hot-swap hooks."""
        self.model = model
        self.metadata = metadata


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory for PayGuard FastAPI service."""
    cfg = settings or get_settings()
    runtime = PayGuardRuntime(cfg)

    app = FastAPI(
        title="PayGuard Fraud Detection API",
        version="0.1.0",
        description="Real-time causal graph-feature fraud scoring with versioning, monitoring, and audit logging.",
    )
    app.state.runtime = runtime

    @app.get("/health", response_model=HealthResponse, tags=["ops"])
    def health() -> HealthResponse:
        rt: PayGuardRuntime = app.state.runtime
        return HealthResponse(
            status="ok",
            active_model=rt.metadata.model_name if rt.metadata else None,
            active_version=rt.metadata.version if rt.metadata else None,
            scored_count=rt.monitoring.total_scored,
        )

    @app.get("/metrics", response_class=PlainTextResponse, tags=["ops"])
    def prometheus_metrics() -> str:
        rt: PayGuardRuntime = app.state.runtime
        return rt.monitoring.render_prometheus_text()

    @app.get("/api/v1/monitoring", tags=["ops"])
    def monitoring_snapshot() -> dict:
        rt: PayGuardRuntime = app.state.runtime
        return rt.monitoring.snapshot()

    @app.get("/api/v1/models", response_model=list[ModelInfoResponse], tags=["models"])
    def list_models() -> list[ModelInfoResponse]:
        rt: PayGuardRuntime = app.state.runtime
        active_name = rt.metadata.model_name if rt.metadata else None
        active_ver = rt.metadata.version if rt.metadata else None
        return [
            ModelInfoResponse(
                model_name=m.model_name,
                version=m.version,
                feature_set=m.feature_set,
                decision_threshold=m.decision_threshold,
                val_pr_auc=m.val_pr_auc,
                test_pr_auc=m.test_pr_auc,
                created_at=m.created_at,
                is_active=(m.model_name == active_name and m.version == active_ver),
            )
            for m in rt.registry.list_models()
        ]

    @app.post("/api/v1/models/{model_name}/activate", response_model=ModelInfoResponse, tags=["models"])
    def activate_model(
        model_name: str,
        version: str = Query(default="latest", description="Model version to activate"),
    ) -> ModelInfoResponse:
        rt: PayGuardRuntime = app.state.runtime
        try:
            meta = rt.activate_model(model_name, version)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return ModelInfoResponse(
            model_name=meta.model_name,
            version=meta.version,
            feature_set=meta.feature_set,
            decision_threshold=meta.decision_threshold,
            val_pr_auc=meta.val_pr_auc,
            test_pr_auc=meta.test_pr_auc,
            created_at=meta.created_at,
            is_active=True,
        )

    @app.post("/api/v1/score", response_model=TransactionScoreResponse, tags=["inference"])
    def score_transaction(payload: TransactionScoreRequest) -> TransactionScoreResponse:
        rt: PayGuardRuntime = app.state.runtime
        if rt.model is None or rt.metadata is None:
            raise HTTPException(
                status_code=503,
                detail="No active model loaded. Run scripts/train_and_evaluate.py or activate a registered model.",
            )

        t0 = time.perf_counter()
        feats = rt.extractor.extract_one(
            timestamp=payload.timestamp,
            sender_id=payload.sender_id,
            receiver_id=payload.receiver_id,
            amount=payload.amount,
            channel=payload.channel,
            merchant_category=payload.merchant_category,
            device_id=payload.device_id,
            ip_address=payload.ip_address,
            commit_state=True,
        )
        cols = rt.metadata.feature_columns
        x_row = pd.DataFrame([{c: feats[c] for c in cols}], columns=cols)

        prob = float(rt.model.predict_proba(x_row)[0, 1])
        prob = min(1.0, max(0.0, prob))
        thr = float(rt.metadata.decision_threshold)
        high_thr = max(thr, rt.settings.high_risk_threshold)

        if prob >= high_thr:
            decision = "BLOCK"
        elif prob >= thr:
            decision = "REVIEW"
        else:
            decision = "APPROVE"

        reasons: list[ReasonCode] = []
        if payload.include_explanation:
            raw_reasons = explain_single_prediction(rt.model, x_row, top_k=5)
            reasons = [ReasonCode(**r) for r in raw_reasons]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        rt.monitoring.record(decision=decision, latency_ms=latency_ms, prob=prob)

        # Persist immutable prediction audit record
        with rt.session_factory() as db:
            db.add(
                PredictionLog(
                    tx_id=payload.tx_id,
                    sender_id=payload.sender_id,
                    receiver_id=payload.receiver_id,
                    amount=payload.amount,
                    channel=payload.channel,
                    merchant_category=payload.merchant_category,
                    model_name=rt.metadata.model_name,
                    model_version=rt.metadata.version,
                    fraud_probability=prob,
                    decision=decision,
                    latency_ms=latency_ms,
                    reasons_json=json.dumps([r.model_dump() for r in reasons]),
                )
            )
            db.commit()

        return TransactionScoreResponse(
            tx_id=payload.tx_id,
            fraud_probability=round(prob, 6),
            decision=decision,  # type: ignore[arg-type]
            model_name=rt.metadata.model_name,
            model_version=rt.metadata.version,
            decision_threshold=thr,
            latency_ms=latency_ms,
            reasons=reasons,
        )

    @app.get("/api/v1/predictions", tags=["audit"])
    def recent_predictions(limit: int = Query(default=25, ge=1, le=200)) -> list[dict]:
        rt: PayGuardRuntime = app.state.runtime
        with rt.session_factory() as db:
            rows = (
                db.query(PredictionLog)
                .order_by(PredictionLog.id.desc())
                .limit(limit)
                .all()
            )
        return [
            {
                "tx_id": r.tx_id,
                "sender_id": r.sender_id,
                "receiver_id": r.receiver_id,
                "amount": r.amount,
                "fraud_probability": r.fraud_probability,
                "decision": r.decision,
                "model_name": r.model_name,
                "model_version": r.model_version,
                "latency_ms": r.latency_ms,
                "scored_at": r.scored_at.isoformat(),
            }
            for r in rows
        ]

    return app


app = create_app()

"""Pydantic request/response contracts with strict input validation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from payguard.data.schema import CHANNELS, MERCHANT_CATEGORIES


class TransactionScoreRequest(BaseModel):
    """Incoming real-time payment event submitted for fraud scoring."""

    tx_id: str = Field(..., min_length=1, max_length=64, examples=["TX_9000001"])
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="ISO-8601 transaction timestamp (defaults to current UTC time).",
    )
    sender_id: str = Field(..., min_length=1, max_length=64, examples=["ACC_00042"])
    receiver_id: str = Field(..., min_length=1, max_length=64, examples=["MER_0012"])
    amount: float = Field(..., gt=0.0, le=1_000_000.0, examples=[245.50])
    currency: str = Field(default="USD", min_length=3, max_length=3)
    channel: Literal["web", "mobile", "api", "pos"] = "mobile"
    merchant_category: str = Field(default="p2p", examples=["crypto"])
    device_id: str = Field(..., min_length=1, max_length=128, examples=["DEV_00042"])
    ip_address: str = Field(..., min_length=3, max_length=64, examples=["10.12.44.8"])
    include_explanation: bool = Field(default=False, description="Attach top-k local reason codes.")

    @field_validator("currency")
    @classmethod
    def _upper_currency(cls, value: str) -> str:
        return value.upper()

    @field_validator("merchant_category")
    @classmethod
    def _validate_category(cls, value: str) -> str:
        v = value.lower()
        if v not in MERCHANT_CATEGORIES:
            raise ValueError(f"merchant_category must be one of {MERCHANT_CATEGORIES}")
        return v

    @field_validator("receiver_id")
    @classmethod
    def _no_self_transfer(cls, value: str, info) -> str:
        sender = info.data.get("sender_id")
        if sender is not None and value == sender:
            raise ValueError("sender_id and receiver_id must differ.")
        return value

    @field_validator("channel")
    @classmethod
    def _validate_channel(cls, value: str) -> str:
        if value not in CHANNELS:
            raise ValueError(f"channel must be one of {CHANNELS}")
        return value


class ReasonCode(BaseModel):
    feature: str
    value: float
    contribution: float
    direction: str


class TransactionScoreResponse(BaseModel):
    tx_id: str
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    decision: Literal["APPROVE", "REVIEW", "BLOCK"]
    model_name: str
    model_version: str
    decision_threshold: float
    latency_ms: float
    reasons: list[ReasonCode] = Field(default_factory=list)


class ModelInfoResponse(BaseModel):
    model_name: str
    version: str
    feature_set: str
    decision_threshold: float
    val_pr_auc: float
    test_pr_auc: float
    created_at: str
    is_active: bool = False


class HealthResponse(BaseModel):
    status: str
    active_model: str | None
    active_version: str | None
    scored_count: int

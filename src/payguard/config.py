"""Centralized configuration for PayGuard using Pydantic Settings."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="PAYGUARD_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: str = "local"
    database_url: str = "sqlite:///./artifacts/payguard.db"
    artifacts_dir: Path = Path("./artifacts")
    reports_dir: Path = Path("./reports")
    mlflow_tracking_uri: str = "sqlite:///artifacts/mlflow.db"

    active_model_name: str = "xgb_tabular_graph"
    active_model_version: str = "latest"
    decision_threshold: float = 0.50
    high_risk_threshold: float = 0.80

    random_seed: int = 42


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()

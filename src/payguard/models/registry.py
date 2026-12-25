"""Lightweight local model registry with semantic version metadata."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class ModelMetadata:
    """Versioned model artifact manifest used by the FastAPI serving layer."""

    model_name: str
    version: str
    feature_set: str
    feature_columns: list[str]
    decision_threshold: float
    val_pr_auc: float
    test_pr_auc: float
    created_at: str
    artifact_file: str


class LocalModelRegistry:
    """Stores and retrieves versioned scikit-learn/XGBoost model artifacts."""

    def __init__(self, artifacts_dir: Path) -> None:
        self.root = Path(artifacts_dir) / "models"
        self.root.mkdir(parents=True, exist_ok=True)

    def save_model(
        self,
        model: Any,
        *,
        model_name: str,
        version: str,
        feature_set: str,
        feature_columns: list[str],
        decision_threshold: float,
        val_pr_auc: float,
        test_pr_auc: float,
    ) -> ModelMetadata:
        import joblib

        model_dir = self.root / model_name / version
        model_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = model_dir / "model.joblib"
        joblib.dump(model, artifact_path)

        meta = ModelMetadata(
            model_name=model_name,
            version=version,
            feature_set=feature_set,
            feature_columns=list(feature_columns),
            decision_threshold=float(decision_threshold),
            val_pr_auc=float(val_pr_auc),
            test_pr_auc=float(test_pr_auc),
            created_at=datetime.now(timezone.utc).isoformat(),
            artifact_file=str(artifact_path),
        )
        (model_dir / "metadata.json").write_text(json.dumps(asdict(meta), indent=2), encoding="utf-8")

        # Update latest pointer
        (self.root / model_name / "latest.txt").write_text(version, encoding="utf-8")
        return meta

    def list_models(self) -> list[ModelMetadata]:
        out: list[ModelMetadata] = []
        for meta_path in sorted(self.root.glob("*/*/metadata.json")):
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            out.append(ModelMetadata(**data))
        return out

    def load_model(self, model_name: str, version: str = "latest") -> tuple[Any, ModelMetadata]:
        import joblib

        if version == "latest":
            pointer = self.root / model_name / "latest.txt"
            if not pointer.exists():
                raise FileNotFoundError(f"No latest version registered for model '{model_name}'.")
            version = pointer.read_text(encoding="utf-8").strip()

        model_dir = self.root / model_name / version
        meta_path = model_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Model metadata not found: {meta_path}")

        meta = ModelMetadata(**json.loads(meta_path.read_text(encoding="utf-8")))
        model = joblib.load(model_dir / "model.joblib")
        return model, meta

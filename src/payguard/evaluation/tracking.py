"""MLflow experiment tracking wrapper with graceful fallback."""

from __future__ import annotations

from typing import Any


def log_experiment_run(
    tracking_uri: str,
    experiment_name: str,
    run_name: str,
    params: dict[str, Any],
    metrics: dict[str, float],
    tags: dict[str, str] | None = None,
) -> str | None:
    """Log a training/evaluation run to MLflow if installed; return run_id or None."""
    try:
        import mlflow
    except ImportError:
        return None

    from pathlib import Path

    if tracking_uri.startswith("sqlite:///"):
        db_path = Path(tracking_uri.replace("sqlite:///", "", 1))
        if str(db_path) != ":memory:":
            db_path.parent.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params({k: str(v) for k, v in params.items()})
        scalar_metrics = {
            k: float(v)
            for k, v in metrics.items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        mlflow.log_metrics(scalar_metrics)
        if tags:
            mlflow.set_tags(tags)
        return str(run.info.run_id)

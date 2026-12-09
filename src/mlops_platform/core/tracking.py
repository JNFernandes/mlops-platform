"""Generic training + experiment tracking. Works with ANY BaseDataset + ModelAdapter."""

import logging
import subprocess

import mlflow

from mlops_platform.config import settings
from mlops_platform.core.interfaces import BaseDataset, DataSplits, ModelAdapter

log = logging.getLogger(__name__)


def _git_commit() -> str:
    """Current commit hash, so every run links back to the exact code version."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def _ensure_experiment(name: str) -> None:
    if mlflow.get_experiment_by_name(name) is None:
        if settings.mlflow_tracking_uri.startswith("sqlite"):
            # Local mode: we choose where model files go (explicit file:/// URI, Windows-safe)
            mlflow.create_experiment(
                name, artifact_location=f"{settings.mlflow_artifact_uri}/{name}"
            )
        else:
            # Server mode (Docker): the MLflow server stores the files itself
            mlflow.create_experiment(name)
    mlflow.set_experiment(name)


def train_and_track(
    dataset: BaseDataset,
    splits: DataSplits,
    model: ModelAdapter,
    experiment: str | None = None,
) -> str:
    """Train one model and record everything in MLflow. Returns the run ID."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    _ensure_experiment(experiment or dataset.name)

    with mlflow.start_run(run_name=model.name) as run:
        mlflow.set_tags(
            {
                "model": model.name,
                "dataset": dataset.name,
                "data_fingerprint": dataset.fingerprint(),
                "git_commit": _git_commit(),
            }
        )
        mlflow.log_params(model.params())

        model.fit(splits)
        metrics = model.evaluate(splits)
        mlflow.log_metrics(metrics)

        model_uri = model.log_model()
        if not model_uri:
            raise RuntimeError(f"{type(model).__name__}.log_model() must return the model URI")
        mlflow.set_tag("model_uri", model_uri)

        log.info(
            "[%s] run=%s  %s",
            model.name,
            run.info.run_id[:8],
            "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()),
        )
        return run.info.run_id

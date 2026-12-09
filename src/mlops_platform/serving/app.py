"""Prediction API: serves whatever model is @champion in the MLflow registry.

Run:     uv run uvicorn mlops_platform.serving.app:app --port 8000
Docs:    http://127.0.0.1:8000/docs
Metrics: http://127.0.0.1:8000/metrics
"""

import asyncio
import logging
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import mlflow
import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import make_asgi_app
from pydantic import BaseModel, Field

from mlops_platform.config import settings
from mlops_platform.core.registry import champion_uri, champion_version
from mlops_platform.serving.metrics import (
    LATENCY,
    MODEL_VERSION,
    PREDICTIONS,
    REQUESTS,
    ROWS,
    InferenceLog,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
log = logging.getLogger("mlops_platform.serving")


class ChampionHolder:
    """Keeps the current champion in memory and swaps it safely when a new one is promoted."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None
        self.version: str | None = None
        self.uri: str | None = None
        self.loaded_at: str | None = None
        self._lock = threading.Lock()

    def refresh(self, force: bool = False) -> bool:
        """Load the champion if it changed (or if force=True). Returns True if a new one loaded."""
        version = str(champion_version(self.model_name))
        if version == self.version and not force:
            return False
        uri = champion_uri(self.model_name)
        model = mlflow.pyfunc.load_model(uri)  # load fully BEFORE swapping -> no downtime
        with self._lock:
            self.model, self.version, self.uri = model, version, uri
            self.loaded_at = datetime.now(UTC).isoformat(timespec="seconds")
        MODEL_VERSION.set(float(version))
        log.info("Serving %s v%s (%s)", self.model_name, version, uri)
        return True

    def predict(self, df: pd.DataFrame):
        with self._lock:
            model, version = self.model, self.version
        if model is None:
            raise HTTPException(503, "No champion model loaded yet")
        return model.predict(df), version


holder = ChampionHolder(settings.serve_model_name)
inference_log = InferenceLog(settings.monitoring_dir / settings.serve_model_name / "inference.csv")


async def watch_champion(every: int) -> None:
    """Background loop: picks up a newly promoted champion without restarting the API."""
    while True:
        await asyncio.sleep(every)
        try:
            await asyncio.to_thread(holder.refresh)
        except Exception:
            log.exception("Champion check failed, keeping the current model")


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        holder.refresh(force=True)
    except Exception:
        log.exception("No champion available at startup; API starts without a model")
    watcher = asyncio.create_task(watch_champion(settings.serve_reload_seconds))
    yield
    watcher.cancel()


app = FastAPI(title="MLOps Platform: prediction API", lifespan=lifespan)
app.mount("/metrics", make_asgi_app())  # Prometheus scrapes this


class PredictRequest(BaseModel):
    records: list[dict[str, Any]] = Field(
        ..., min_length=1, description="One dict per row: {feature_name: value}"
    )


class PredictResponse(BaseModel):
    model_name: str
    model_version: str
    predictions: list[Any]


@app.get("/health")
def health() -> dict:
    """Is the API up, and is a model loaded? Used by Docker/Kubernetes health checks."""
    return {"status": "ok", "model_loaded": holder.model is not None}


@app.get("/model")
def model_info() -> dict:
    """Which model is being served right now."""
    return {
        "model_name": holder.model_name,
        "version": holder.version,
        "uri": holder.uri,
        "loaded_at": holder.loaded_at,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    df = pd.DataFrame(request.records)
    with LATENCY.time():
        try:
            preds, version = holder.predict(df)
        except HTTPException:
            REQUESTS.labels(status="unavailable").inc()
            raise
        except Exception as e:  # wrong columns/types -> MLflow schema enforcement fails
            REQUESTS.labels(status="invalid_input").inc()
            raise HTTPException(422, f"Invalid input: {e}") from e

    predictions = pd.Series(preds).tolist()
    REQUESTS.labels(status="ok").inc()
    ROWS.labels(model_version=version).inc(len(predictions))
    for p in predictions:
        PREDICTIONS.labels(prediction=str(p)).inc()
    inference_log.append(df, predictions, version)

    return PredictResponse(
        model_name=holder.model_name, model_version=version, predictions=predictions
    )


@app.post("/reload")
def reload() -> dict:
    """Force-reload the champion now (instead of waiting for the background check)."""
    try:
        changed = holder.refresh(force=True)
    except Exception as e:
        raise HTTPException(503, f"Could not load champion: {e}") from e
    return {"reloaded": changed, "version": holder.version}

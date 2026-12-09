"""What the API records about itself: Prometheus metrics + a log of every input it saw."""

import threading
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from prometheus_client import Counter, Gauge, Histogram

# Prometheus metrics: exposed at /metrics, scraped by Prometheus (Step 7)
REQUESTS = Counter("predict_requests_total", "Prediction requests", ["status"])
ROWS = Counter("predicted_rows_total", "Rows predicted", ["model_version"])
PREDICTIONS = Counter("predictions_by_class_total", "Predicted values", ["prediction"])
LATENCY = Histogram("predict_latency_seconds", "Time spent handling /predict")
MODEL_VERSION = Gauge("served_model_version", "Model version currently served")


class InferenceLog:
    """Appends every input row + its prediction to a CSV. Drift detection reads this file.

    In production this would go to a database or object storage; a CSV keeps it visible.
    """

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def append(self, df: pd.DataFrame, predictions: list, version: str) -> None:
        out = df.copy()
        out["prediction"] = predictions
        out["model_version"] = version
        out["timestamp"] = datetime.now(UTC).isoformat(timespec="seconds")
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            out.to_csv(self.path, mode="a", header=not self.path.exists(), index=False)

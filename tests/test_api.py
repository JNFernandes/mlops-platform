"""Prediction API, tested in-process (no server needed)."""

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from mlops_platform.core.registry import promote_best
from mlops_platform.core.tracking import train_and_track
from mlops_platform.models.sklearn_model import SklearnModel
from mlops_platform.serving import app as api


@pytest.fixture
def api_client(make_dataset, tmp_path, monkeypatch):
    """Train + promote a champion, then start the API against it."""
    dataset = make_dataset()
    splits = dataset.run()
    run_id = train_and_track(
        dataset, splits, SklearnModel("logreg", LogisticRegression(max_iter=1000))
    )
    promote_best([run_id], dataset.name, metric="f1")

    # Point the API's module-level objects at this test's model and a temp log file
    monkeypatch.setattr(api.holder, "model_name", dataset.name)
    monkeypatch.setattr(api.inference_log, "path", tmp_path / "inference.csv")

    rows = pd.read_csv(splits.test).drop(columns=["target"]).head(3)
    with TestClient(api.app) as client:  # runs startup: loads the champion
        yield client, rows


def test_health_reports_model_loaded(api_client):
    client, _ = api_client
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_one_prediction_per_row(api_client):
    client, rows = api_client
    response = client.post("/predict", json={"records": rows.to_dict(orient="records")})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "1"
    assert len(body["predictions"]) == 3


def test_predict_rejects_wrong_columns(api_client):
    client, _ = api_client
    response = client.post("/predict", json={"records": [{"foo": 1}]})
    assert response.status_code == 422


def test_predictions_are_logged_and_counted(api_client):
    client, rows = api_client
    client.post("/predict", json={"records": rows.to_dict(orient="records")})
    assert api.inference_log.path.exists()
    assert "predict_requests_total" in client.get("/metrics/").text

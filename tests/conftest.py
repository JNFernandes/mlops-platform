"""Shared test setup. pytest loads this automatically."""

import pandas as pd
import pytest
from sklearn.datasets import make_classification

from mlops_platform.config import settings
from mlops_platform.datasets.tabular import TabularDataset, TabularSpec


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    """Every test gets its own empty data folder and MLflow database (never your real ones)."""
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "monitoring_dir", tmp_path / "monitoring")
    monkeypatch.setattr(
        settings, "mlflow_tracking_uri", f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    )
    monkeypatch.setattr(settings, "mlflow_artifact_uri", (tmp_path / "mlruns").as_uri())
    return tmp_path


@pytest.fixture
def base_df() -> pd.DataFrame:
    """Small synthetic binary-classification dataset: 200 rows, 5 features."""
    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(5)])
    df["target"] = y
    return df


@pytest.fixture
def make_dataset(base_df):
    """Factory: build a TabularDataset with an optional custom source and spec options."""

    def _make(source=None, **spec_options) -> TabularDataset:
        return TabularDataset(
            name="test_model",
            source=source or (lambda: base_df),
            spec=TabularSpec(**spec_options),
        )

    return _make

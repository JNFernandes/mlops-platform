"""Contracts between the platform and each project.

The platform (pipelines, tracking, serving) only ever calls these methods,
so any data type works as long as a class implements them.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class DataSplits:
    """Where the prepared data ended up. Paths can be CSVs, Parquet files, folders..."""

    train: Path
    test: Path
    validation: Path | None = None


class BaseDataset(ABC):
    name: str  # used for folder names and experiment tracking

    @abstractmethod
    def ingest(self) -> None:
        """Fetch raw data and store it under data/raw/."""

    @abstractmethod
    def validate(self) -> None:
        """Raise ValueError if the raw data is unusable."""

    @abstractmethod
    def split(self) -> DataSplits:
        """Create train/test sets under data/processed/ and return their paths."""

    def run(self) -> DataSplits:
        """The standard sequence. The platform calls this; projects rarely override it."""
        self.ingest()
        self.validate()
        return self.split()

    def fingerprint(self) -> str:
        """ID of the exact data version (e.g. a hash). Logged with every training run."""
        return "unknown"


class ModelAdapter(ABC):
    """Contract for anything trainable: scikit-learn, XGBoost, PyTorch...

    The platform never imports a specific ML library. It only calls these methods.
    """

    name: str

    @abstractmethod
    def params(self) -> dict[str, Any]:
        """Hyperparameters to record."""

    @abstractmethod
    def fit(self, splits: DataSplits) -> None:
        """Train on splits.train."""

    @abstractmethod
    def evaluate(self, splits: DataSplits) -> dict[str, float]:
        """Return metrics computed on splits.test."""

    @abstractmethod
    def log_model(self) -> str:
        """Save the trained model into the active MLflow run. Return its model URI."""

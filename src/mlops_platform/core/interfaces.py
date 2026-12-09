"""Contracts between the platform and each project.

The platform (pipelines, tracking, serving) only ever calls these methods,
so any data type works as long as a class implements them.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path


@dataclass
class DataSplits:
    """Where the prepared data ended up. Paths can be CSVs, folders, manifests..."""
    train: Path
    test: Path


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
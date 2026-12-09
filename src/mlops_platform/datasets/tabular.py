"""Ready-made BaseDataset for tabular data in a single table."""

import hashlib
import logging
from collections.abc import Callable
from typing import Literal

import pandas as pd
from pydantic import BaseModel
from sklearn.model_selection import train_test_split

from mlops_platform.config import settings
from mlops_platform.core.interfaces import BaseDataset, DataSplits

log = logging.getLogger(__name__)


class TabularSpec(BaseModel):
    """Rules describing one tabular dataset."""

    target: str = "target"
    task: Literal["classification", "regression"] = "classification"
    allowed_target_values: list[int] | None = [0, 1]  # None = any value
    allow_nulls: bool = False
    split_strategy: Literal["random", "time"] = "random"
    time_column: str | None = None


class TabularDataset(BaseDataset):
    def __init__(self, name: str, source: Callable[[], pd.DataFrame], spec: TabularSpec):
        self.name = name
        self.source = source  # any function returning a DataFrame: CSV, SQL, API...
        self.spec = spec
        self.raw_path = settings.data_dir / "raw" / f"{name}.csv"
        processed = settings.data_dir / "processed" / name
        self.train_path = processed / "train.csv"
        self.test_path = processed / "test.csv"

    def ingest(self) -> None:
        df = self.source()
        self.raw_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.raw_path, index=False)
        log.info("[%s] Ingested %d rows x %d cols", self.name, *df.shape)

    def validate(self) -> None:
        df = pd.read_csv(self.raw_path)
        spec, errors = self.spec, []

        if df.empty:
            errors.append("Dataset is empty")
        if spec.target not in df.columns:
            errors.append(f"Missing target column '{spec.target}'")
        elif spec.allowed_target_values is not None:
            bad = set(df[spec.target].unique()) - set(spec.allowed_target_values)
            if bad:
                errors.append(f"Unexpected target values: {bad}")
        if not spec.allow_nulls and df.isna().any().any():
            nulls = df.isna().sum()
            errors.append(f"Null values: {nulls[nulls > 0].to_dict()}")
        if spec.split_strategy == "time" and spec.time_column not in df.columns:
            errors.append(f"Time split needs column '{spec.time_column}'")

        if errors:
            raise ValueError(f"[{self.name}] Validation failed:\n- " + "\n- ".join(errors))
        log.info("[%s] Validation passed", self.name)

    def split(self) -> DataSplits:
        df, spec = pd.read_csv(self.raw_path), self.spec

        if spec.split_strategy == "time":
            df = df.sort_values(spec.time_column)  # past -> train, future -> test
            cut = int(len(df) * (1 - settings.test_size))
            train, test = df.iloc[:cut], df.iloc[cut:]
        else:
            stratify = df[spec.target] if spec.task == "classification" else None
            train, test = train_test_split(
                df,
                test_size=settings.test_size,
                random_state=settings.random_state,
                stratify=stratify,
            )

        self.train_path.parent.mkdir(parents=True, exist_ok=True)
        train.to_csv(self.train_path, index=False)
        test.to_csv(self.test_path, index=False)
        log.info(
            "[%s] Split (%s) -> train=%d, test=%d",
            self.name,
            spec.split_strategy,
            len(train),
            len(test),
        )
        return DataSplits(train=self.train_path, test=self.test_path)

    def fingerprint(self) -> str:
        """md5 of the raw file: same idea as DVC's hash. Changes if any value changes."""
        return hashlib.md5(self.raw_path.read_bytes()).hexdigest()

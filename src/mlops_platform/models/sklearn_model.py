"""ModelAdapter for any scikit-learn estimator or Pipeline, on tabular CSV splits."""
from typing import Any, Literal

import mlflow
import numpy as np
import pandas as pd
from sklearn import metrics as skm
from sklearn.base import BaseEstimator

from mlops_platform.core.interfaces import DataSplits, ModelAdapter


class SklearnModel(ModelAdapter):
    def __init__(
        self,
        name: str,
        estimator: BaseEstimator,
        target: str = "target",
        task: Literal["classification", "regression"] = "classification",
        trusted_types: list[str] | None = None,
    ):
        self.name = name
        self.estimator = estimator
        self.target = target
        self.task = task
        self.trusted_types = trusted_types  # types we trust when saving with skops
        self._input_example: pd.DataFrame | None = None

    def _load(self, path) -> tuple[pd.DataFrame, pd.Series]:
        df = pd.read_csv(path)
        return df.drop(columns=[self.target]), df[self.target]

    def params(self) -> dict[str, Any]:
        # Keep only simple values: nested objects (e.g. pipeline steps) aren't useful as params
        return {
            k: v
            for k, v in self.estimator.get_params(deep=True).items()
            if v is None or isinstance(v, (int, float, str, bool))
        }

    def fit(self, splits: DataSplits) -> None:
        X, y = self._load(splits.train)
        self.estimator.fit(X, y)
        self._input_example = X.head(5)  # stored with the model -> documents the expected input

    def evaluate(self, splits: DataSplits) -> dict[str, float]:
        X, y = self._load(splits.test)
        pred = self.estimator.predict(X)

        if self.task == "regression":
            return {
                "rmse": float(np.sqrt(skm.mean_squared_error(y, pred))),
                "mae": float(skm.mean_absolute_error(y, pred)),
                "r2": float(skm.r2_score(y, pred)),
            }

        average = "binary" if y.nunique() <= 2 else "macro"
        results = {
            "accuracy": float(skm.accuracy_score(y, pred)),
            "precision": float(skm.precision_score(y, pred, average=average)),
            "recall": float(skm.recall_score(y, pred, average=average)),
            "f1": float(skm.f1_score(y, pred, average=average)),
        }
        if average == "binary" and hasattr(self.estimator, "predict_proba"):
            proba = self.estimator.predict_proba(X)[:, 1]
            results["roc_auc"] = float(skm.roc_auc_score(y, proba))
        return results

    def log_model(self) -> None:
        extra = {}
        if self.trusted_types:
            # Only needed for some models (e.g. trees). We trained it ourselves -> safe.
            extra["skops_trusted_types"] = self.trusted_types
        mlflow.sklearn.log_model(
            sk_model=self.estimator,
            name="model",
            input_example=self._input_example,
            **extra,
        )
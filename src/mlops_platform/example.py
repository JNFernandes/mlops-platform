"""Breast cancer project: dataset + candidates + a Prefect flow using the platform pipeline.

Run once:        uv run python -m mlops_platform.example
Serve on cron:   uv run python -m mlops_platform.example serve
"""
import logging
import sys

import pandas as pd
from prefect import flow
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlops_platform.datasets.tabular import TabularDataset, TabularSpec
from mlops_platform.models.sklearn_model import SklearnModel
from mlops_platform.pipelines.training import run_training


def load_breast_cancer_df() -> pd.DataFrame:
    df = load_breast_cancer(as_frame=True).frame
    df.columns = [c.replace(" ", "_") for c in df.columns]
    return df


dataset = TabularDataset(
    name="breast_cancer",
    source=load_breast_cancer_df,
    spec=TabularSpec(),
)

candidates = [
    SklearnModel(
        "logreg",
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    ),
    SklearnModel(
        "random_forest",
        RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42),
        trusted_types=["sklearn.tree._tree.Tree"],
    ),
]


@flow(name="breast-cancer-training", log_prints=True)
def breast_cancer_training(metric: str = "f1", min_delta: float = 0.0) -> None:
    """Parameters are simple values -> they can be changed from the Prefect UI."""
    result = run_training(dataset, candidates, metric=metric, min_delta=min_delta)
    print(result)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    if "serve" in sys.argv:
        # Long-running process: runs the flow every night at 02:00, plus on-demand from the UI
        breast_cancer_training.serve(name="nightly", cron="0 2 * * *")
    else:
        breast_cancer_training()
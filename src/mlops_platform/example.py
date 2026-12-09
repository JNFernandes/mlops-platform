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

from datetime import datetime

from mlops_platform.config import settings
from mlops_platform.pipelines.monitoring import check_drift

from prefect import flow, serve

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


@flow(name="breast-cancer-monitoring", log_prints=True)
def breast_cancer_monitoring(window: int = 100, retrain_on_drift: bool = True) -> None:
    """Compare the latest production inputs with the training data; retrain if they drifted."""
    log_path = settings.monitoring_dir / dataset.name / "inference.csv"
    if not log_path.exists():
        print("No production traffic logged yet, nothing to check")
        return

    target = dataset.spec.target
    reference = pd.read_csv(dataset.train_path).drop(columns=[target])
    current = pd.read_csv(log_path).tail(window)  # most recent requests only

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report = settings.monitoring_dir / dataset.name / f"drift-{stamp}.html"
    result = check_drift(reference, current, report, settings.drift_share_threshold)

    if result.drifted and retrain_on_drift:
        print("Drift detected: starting the training flow")
        breast_cancer_training()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    if "serve" in sys.argv:
        # Long-running: training every night at 02:00, drift check every hour
        serve(
            breast_cancer_training.to_deployment(name="nightly", cron="0 2 * * *"),
            breast_cancer_monitoring.to_deployment(name="hourly", cron="0 * * * *"),
        )
    elif "monitor" in sys.argv:
        breast_cancer_monitoring()
    else:
        breast_cancer_training()
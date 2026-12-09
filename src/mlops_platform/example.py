"""Demo: one dataset, several candidate models, all tracked in MLflow."""
import logging

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from mlops_platform.core.tracking import train_and_track
from mlops_platform.datasets.tabular import TabularDataset, TabularSpec
from mlops_platform.models.sklearn_model import SklearnModel
from mlops_platform.core.registry import promote_best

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

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    splits = dataset.run()
    run_ids = [train_and_track(dataset, splits, model) for model in candidates]
    result = promote_best(run_ids, model_name=dataset.name, metric="f1")
    print(result)
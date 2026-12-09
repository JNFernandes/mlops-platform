"""Demo dataset for building the platform. Real projects do the same in their own repo."""
import logging

import pandas as pd
from sklearn.datasets import load_breast_cancer

from mlops_platform.datasets.tabular import TabularDataset, TabularSpec


def load_breast_cancer_df() -> pd.DataFrame:
    df = load_breast_cancer(as_frame=True).frame
    df.columns = [c.replace(" ", "_") for c in df.columns]
    return df


dataset = TabularDataset(
    name="breast_cancer",
    source=load_breast_cancer_df,
    spec=TabularSpec(),  # defaults: binary classification, random split
)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    print(dataset.run())
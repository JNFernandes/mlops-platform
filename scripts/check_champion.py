"""Load whatever model is currently @champion and predict. Exactly what the API will do."""

import pandas as pd

from mlops_platform.config import settings
from mlops_platform.core.registry import champion_uri, load_champion

print("Champion files:", champion_uri("breast_cancer"))
model = load_champion("breast_cancer")

X = pd.read_csv(settings.data_dir / "processed" / "breast_cancer" / "test.csv")
X = X.drop(columns=["target"]).head(5)
print("Predictions:", model.predict(X))

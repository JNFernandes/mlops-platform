"""Send 5 real rows from the test set to the running API and print the answer."""

import httpx
import pandas as pd

from mlops_platform.config import settings

API = "http://127.0.0.1:8000"

test = pd.read_csv(settings.data_dir / "processed" / "breast_cancer" / "test.csv").head(5)
X, y = test.drop(columns=["target"]), test["target"]

print("Model:", httpx.get(f"{API}/model").json())

response = httpx.post(f"{API}/predict", json={"records": X.to_dict(orient="records")})
response.raise_for_status()
result = response.json()

print("Served by version:", result["model_version"])
print("Predictions:", result["predictions"])
print("True labels:", y.tolist())

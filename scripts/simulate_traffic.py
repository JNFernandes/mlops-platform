"""Send the test set to the API as fake production traffic.

Normal:   uv run python scripts/simulate_traffic.py
Drifted:  uv run python scripts/simulate_traffic.py --drift
"""

import sys

import httpx
import pandas as pd

from mlops_platform.config import settings

API = "http://127.0.0.1:8000"
# Size-related features: imagine a new imaging device that measures everything 80% larger
SHIFTED = [
    "mean_radius",
    "mean_perimeter",
    "mean_area",
    "worst_radius",
    "worst_perimeter",
    "worst_area",
    "mean_concavity",
    "worst_concavity",
    "mean_compactness",
    "worst_compactness",
]

X = pd.read_csv(settings.data_dir / "processed" / "breast_cancer" / "test.csv")
X = X.drop(columns=["target"])
if "--drift" in sys.argv:
    X[SHIFTED] = X[SHIFTED] * 1.8
    print(f"Simulating drift in {len(SHIFTED)} of {X.shape[1]} columns")

for start in range(0, len(X), 10):  # send in batches of 10 rows
    batch = X.iloc[start : start + 10]
    httpx.post(
        f"{API}/predict", json={"records": batch.to_dict(orient="records")}
    ).raise_for_status()

print(f"Sent {len(X)} rows to {API}")

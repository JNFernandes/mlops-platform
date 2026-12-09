<p align="center">
  <img src="docs/images/banner.svg" alt="MLOps Platform: from data to production model, on one command" width="100%">
</p>

<p align="center">
  <a href="https://github.com/JNFernandes/mlops-platform/actions/workflows/ci.yml"><img src="https://github.com/JNFernandes/mlops-platform/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/MLflow-3-0194E2?logo=mlflow&logoColor=white" alt="MLflow 3">
  <img src="https://img.shields.io/badge/Prefect-3-024DFD?logo=prefect&logoColor=white" alt="Prefect 3">
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/Docker-compose-2496ED?logo=docker&logoColor=white" alt="Docker Compose">
  <img src="https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white" alt="uv">
  <img src="https://img.shields.io/badge/license-MIT-green" alt="MIT">
</p>

<p align="center">
  <b>A reusable, production-style MLOps platform.</b><br>
  Plug in a dataset and a model. Get versioned data, tracked experiments, gated promotion,<br>
  a live prediction API, dashboards and drift-triggered retraining, all from <code>docker compose up</code>.
</p>

---

## Overview

Most ML projects stop at a notebook. This platform covers everything that comes **after** the model works: making it reproducible, deciding safely when a new model replaces the old one, serving it, watching it in production, and retraining it when the world changes.

It is **model-agnostic by design**. The platform never imports scikit-learn or PyTorch directly. It talks to two small contracts, `BaseDataset` and `ModelAdapter`. A new project implements those two classes and inherits the full pipeline, registry, API, monitoring and CI with no changes to the platform itself.

<table>
<tr>
<td width="33%" valign="top">

**🔁 Reproducible**<br>
Every run records its parameters, metrics, model files, the **hash of the exact data** and the **git commit** that produced it.

</td>
<td width="33%" valign="top">

**🛡️ Safe by default**<br>
A new model reaches production **only if it beats the current champion**. Ties and regressions are rejected and the reason is logged.

</td>
<td width="33%" valign="top">

**📡 Self-healing**<br>
Production inputs are checked for drift every hour. When the data shifts, retraining starts on its own and goes through the same gate.

</td>
</tr>
</table>

---

## Architecture

<p align="center">
  <img src="docs/images/architecture.svg" alt="Platform architecture" width="100%">
</p>

| Service | Tool | Port | Role |
|---|---|---|---|
| **pipeline** | Prefect worker | | Runs the flows: training nightly, drift check hourly |
| **prefect** | Prefect server | `4200` | Orchestration UI, schedules, run history and logs |
| **mlflow** | MLflow server | `5000` | Experiment tracking, model registry, artifact store (over HTTP) |
| **api** | FastAPI + Uvicorn | `8000` | Serves `@champion`, logs inputs, exposes `/metrics` |
| **prometheus** | Prometheus | `9090` | Scrapes API metrics every 5 s |
| **grafana** | Grafana | `3000` | Pre-provisioned *Prediction API* dashboard |

All Python services run from **one Docker image** built from `uv.lock`, so the server, pipeline and API always use exactly the same library versions.

---

## The continuous training loop

<p align="center">
  <img src="docs/images/lifecycle.svg" alt="Continuous training loop" width="88%">
</p>

### 1 · Data

`BaseDataset` defines three steps (`ingest → validate → split`) and the platform calls them in that order. The built-in `TabularDataset` handles any single-table source through a `TabularSpec`:

- **Validation fails fast:** missing target, unexpected labels, nulls, a missing time column
- **Split strategy per project:** stratified random for classification, or **time-based** for time series (never trains on the future)
- **Fingerprint:** an md5 of the raw data, logged with every run. Raw files are versioned with **DVC**.

### 2 · Train

Each candidate is a `ModelAdapter` with four methods: `params`, `fit`, `evaluate` and `log_model`. `SklearnModel` wraps any scikit-learn estimator or pipeline. A PyTorch or XGBoost adapter plugs in the same way.

### 3 · Track

`train_and_track()` records **everything** in MLflow, whatever the model type:

| Recorded | Example |
|---|---|
| Parameters | `n_estimators=200`, `max_depth=6` |
| Metrics | `f1`, `roc_auc`, `rmse`, … |
| Model | files + input schema + pinned requirements |
| Lineage tags | `data_fingerprint`, `git_commit`, `model_uri` |

### 4 · Gate

<p align="center">
  <img src="docs/images/gate.svg" alt="Champion / challenger gate" width="100%">
</p>

The batch winner is registered as a new version and labelled `@challenger`. It takes the `@champion` alias **only** if it improves the project's metric by more than `min_delta`. Aliases are movable labels, so a **rollback is just moving the alias back** to an older version, with no redeploy.

### 5 · Serve

The API never refers to a version number. It asks the registry for `@champion`, loads it **fully before swapping** (zero downtime), and re-checks the alias every 30 s:

```mermaid
sequenceDiagram
    autonumber
    participant P as Prefect pipeline
    participant R as MLflow registry
    participant A as FastAPI
    participant C as Client

    C->>A: POST /predict (served by v1)
    P->>R: register v2, gate passes
    R-->>R: @champion → v2
    loop every 30 s
        A->>R: which version is @champion?
    end
    A->>R: download v2
    A-->>A: swap v1 → v2 in memory
    C->>A: POST /predict (served by v2, no restart)
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | `{"records": [{feature: value, …}]}` → predictions + the version that answered |
| `GET /health` | liveness + whether a model is loaded (Docker health check) |
| `GET /model` | name, version, URI and load time of the served model |
| `POST /reload` | force an immediate champion refresh |
| `GET /metrics` | Prometheus metrics |
| `GET /docs` | interactive OpenAPI docs |

Inputs are validated against the **schema stored with the model**, so wrong columns or types return a clear `422` instead of a wrong prediction.

### 6 · Monitor

**Operational metrics**, scraped by Prometheus and charted in Grafana:

| Metric | Type | Shows |
|---|---|---|
| `predict_requests_total{status}` | counter | traffic and error rate (`ok`, `invalid_input`, `unavailable`) |
| `predict_latency_seconds` | histogram | p50 / p95 latency |
| `predicted_rows_total{model_version}` | counter | volume per model version |
| `predictions_by_class_total{prediction}` | counter | prediction distribution, an early sign of silent failure |
| `served_model_version` | gauge | which version is live |

**Data drift:** every request is appended to an inference log. Each hour the monitoring flow compares the latest production inputs with the training data using **Evidently** (a Kolmogorov–Smirnov test per column). If more than **30 % of columns** drifted, it writes an HTML report and **starts the training flow**, which goes through the gate like any other run.

---

## Getting started

### Prerequisites

- [Docker Desktop](https://www.docker.com/products/docker-desktop/) (engine running)
- [uv](https://docs.astral.sh/uv/) for local development and tests
- Git (DVC is installed as a dev dependency)

### Run the whole platform

```bash
git clone https://github.com/JNFernandes/mlops-platform.git
cd mlops-platform
docker compose up -d --build
```

Train the first model, so a champion exists:

```bash
docker compose exec pipeline python -m mlops_platform.example
```

Then open:

| | URL |
|---|---|
| 🧪 MLflow (switch to *Model training* mode) | http://localhost:5000 |
| 🔄 Prefect | http://localhost:4200 |
| ⚡ API docs | http://localhost:8000/docs |
| 📈 Grafana (`admin` / `admin`) | http://localhost:3000 |
| 🔎 Prometheus | http://localhost:9090 |

### See the loop in action

```bash
uv sync
uv run python scripts/simulate_traffic.py            # normal production traffic
uv run python scripts/simulate_traffic.py --drift    # 10 of 30 features shifted ×1.8
```

Then trigger **breast-cancer-monitoring / hourly** from the Prefect UI (*Run → Quick run*). It flags the 10 shifted columns, writes the drift report and starts retraining as a subflow.

### Everyday commands

```bash
docker compose ps                 # status + health
docker compose logs -f api        # follow one service
docker compose up -d --build      # rebuild after code changes
docker compose down               # stop (data kept in named volumes)
```

---

## Add a new project

A project is two classes and a flow. Nothing in the platform changes.

```python
from mlops_platform.core.interfaces import BaseDataset, DataSplits, ModelAdapter
from mlops_platform.pipelines.training import run_training
from prefect import flow


class TurbofanDataset(BaseDataset):          # any data: tables, images, point clouds…
    name = "turbofan"
    def ingest(self): ...                    # fetch raw data into data/raw/
    def validate(self): ...                  # raise ValueError on bad data
    def split(self) -> DataSplits: ...       # time-based for time series


class LSTMModel(ModelAdapter):               # any framework
    name = "lstm"
    def params(self): ...
    def fit(self, splits): ...
    def evaluate(self, splits): ...          # {"rmse": ...}
    def log_model(self) -> str: ...          # mlflow.pytorch.log_model(...).model_uri


@flow(name="turbofan-training")
def turbofan_training():
    run_training(TurbofanDataset(), [LSTMModel()], metric="rmse", higher_is_better=False)
```

Install the platform into the project with `uv add git+https://github.com/JNFernandes/mlops-platform`.

---

## Tests & CI

```bash
uv run pytest
```

Every test runs against its **own temporary data folder and MLflow database**, so the suite never touches real experiments.

| Suite | Covers |
|---|---|
| `test_data.py` | stratified split, label and null validation, time split ordering, fingerprint changes |
| `test_training.py` | first model promoted, ties rejected, champion loads and predicts, adapters must return a model URI |
| `test_api.py` | health, predictions, schema rejection (`422`), inference log and metrics |
| `test_drift.py` | no false alarm on the same distribution, shifted columns detected |

**GitHub Actions** runs on every push and pull request:

```mermaid
flowchart LR
    A([git push]) --> B[uv sync --frozen]
    B --> C[ruff check]
    C --> D[ruff format --check]
    D --> E[pytest]
    E --> F[docker build]
    F --> G([✅ green commit])

    style A fill:#534AB7,color:#fff,stroke:none
    style G fill:#1D9E75,color:#fff,stroke:none
    style E fill:#D85A30,color:#fff,stroke:none
    style F fill:#2F6FD6,color:#fff,stroke:none
```

---

## Project structure

```
mlops-platform/
├── src/mlops_platform/
│   ├── config.py                  settings (override with MLP_* env vars)
│   ├── core/
│   │   ├── interfaces.py          BaseDataset · ModelAdapter · DataSplits
│   │   ├── tracking.py            train_and_track(): MLflow logging + lineage
│   │   └── registry.py            champion/challenger gate · load_champion()
│   ├── datasets/
│   │   └── tabular.py             TabularDataset + TabularSpec
│   ├── models/
│   │   └── sklearn_model.py       SklearnModel adapter
│   ├── pipelines/
│   │   ├── training.py            Prefect tasks: prepare → train → gate
│   │   └── monitoring.py          Prefect task: drift check
│   ├── monitoring/
│   │   └── drift.py               Evidently drift detection + HTML report
│   ├── serving/
│   │   ├── app.py                 FastAPI app · champion hot-swap
│   │   └── metrics.py             Prometheus metrics · inference log
│   └── example.py                 demo project: dataset, candidates, flows
├── tests/                         pytest suite (isolated MLflow per test)
├── scripts/                       call_api · check_champion · simulate_traffic
├── infra/
│   ├── prometheus/prometheus.yml
│   └── grafana/                   datasource + dashboard provisioning
├── docs/images/                   diagrams used in this README
├── Dockerfile                     one image for every Python service
├── docker-compose.yml             the whole platform
├── .github/workflows/ci.yml       lint · format · tests · image build
├── pyproject.toml / uv.lock       dependencies, locked
└── data/                          DVC-tracked raw data (+ local outputs)
```

---

## Configuration

Every setting lives in `config.py` and can be overridden with an `MLP_`-prefixed environment variable or a `.env` file.

| Variable | Default | Description |
|---|---|---|
| `MLP_MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` (local) · `http://mlflow:5000` (Docker) | where runs and models go |
| `MLP_SERVE_MODEL_NAME` | `breast_cancer` | registered model the API serves |
| `MLP_SERVE_RELOAD_SECONDS` | `30` | how often the API checks for a new champion |
| `MLP_DRIFT_SHARE_THRESHOLD` | `0.3` | drift alarm when this share of columns drifted |
| `MLP_TEST_SIZE` | `0.2` | test split size |
| `PREFECT_API_URL` | `http://prefect:4200/api` (Docker) | Prefect server the pipeline reports to |

---

## Design decisions

| Decision | Why |
|---|---|
| **Contracts, not frameworks** | `BaseDataset` and `ModelAdapter` keep the platform independent of data formats and ML libraries. |
| **Aliases over version numbers** | Production asks for `@champion`. Promotion and rollback move a label and never require a redeploy. |
| **Gate rejects ties** | Replacing a working model with an equal one only adds risk. |
| **Load before swap** | The API never serves a half-loaded model, so there's no downtime during promotion. |
| **Artifacts over HTTP** | In Docker, MLflow serves model files itself, so no container depends on another's file paths. |
| **One image, locked deps** | `uv sync --frozen` keeps the containers on exactly the versions in `uv.lock`. |
| **`pandas<3` pin** | Evidently doesn't support pandas 3 yet. Remove the pin when it does. |

---

## Roadmap

This repository is **Phase 0** of an ML engineering series. Each phase is a separate project built on this platform.

| Phase | Project | Adds to the platform |
|---|---|---|
| **0** | **MLOps platform** *(this repo)* | the foundation |
| 1 | Predictive maintenance (NASA C-MAPSS) | time series, regression, drift-driven retraining on new data |
| 2 | Fraud detection | heavy class imbalance, cost-based thresholds, SHAP |
| 3 | Multimodal visual search | CLIP embeddings, vector DB, ONNX/TensorRT + Triton |
| 4 | Synthetic data factory | diffusion fine-tuning (LoRA), GPU job queues, dataset versioning |
| 5 | 3D generative *(optional)* | Gaussian splatting from multi-view captures |

---

## License

MIT

"""Platform-wide settings. Nothing dataset-specific lives here.

Paths are relative to the PROJECT that uses the platform: the nearest folder, from where
you run the code upwards, that contains a pyproject.toml. Running inside mlops-platform
gives the platform's folder; running inside predictive-maintenance gives that project's
folder. Any value can be overridden with an MLP_* environment variable.
"""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


def find_project_root(start: Path | None = None) -> Path:
    """Walk up from `start` (default: the current folder) to the first pyproject.toml."""
    start = (start or Path.cwd()).resolve()
    for folder in [start, *start.parents]:
        if (folder / "pyproject.toml").exists():
            return folder
    return start


ROOT = find_project_root()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_prefix="MLP_")

    # Data
    data_dir: Path = ROOT / "data"
    test_size: float = 0.2
    random_state: int = 42

    # MLflow
    mlflow_tracking_uri: str = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    mlflow_artifact_uri: str = (ROOT / "mlruns").as_uri()

    # Serving
    serve_model_name: str = "breast_cancer"  # which registered model the API serves
    serve_reload_seconds: int = 30  # how often to check for a new champion

    # Monitoring
    monitoring_dir: Path = ROOT / "data" / "monitoring"
    drift_share_threshold: float = 0.3  # drift alarm if >30% of columns drifted


settings = Settings()
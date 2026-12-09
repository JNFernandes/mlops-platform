"""Platform-wide settings. Nothing dataset-specific lives here."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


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
    serve_reload_seconds: int = 30           # how often to check for a new champion

    # Monitoring
    monitoring_dir: Path = ROOT / "data" / "monitoring"
    drift_share_threshold: float = 0.3  # drift alarm if >30% of columns drifted


settings = Settings()
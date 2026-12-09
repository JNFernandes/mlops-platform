"""Platform-wide settings. Nothing dataset-specific lives here."""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_prefix="MLP_")
    mlflow_artifact_uri: str = (ROOT / "mlruns").as_uri()  # file:///C:/... on Windows

    data_dir: Path = ROOT / "data"
    mlflow_tracking_uri: str = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
    test_size: float = 0.2
    random_state: int = 42


settings = Settings()
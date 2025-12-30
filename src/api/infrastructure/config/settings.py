"""
Application settings using pydantic-settings.

These settings are loaded from environment variables.
"""
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application configuration settings."""

    # MLflow configuration
    mlflow_tracking_uri: str = "http://mlflow:5000"
    model_name: str = "churn_classifier"
    model_stage: str = "Production"

    # Feast configuration
    feast_repo_path: str = "/app/feature_repo"

    # Prediction logging
    predictions_path: str = "/data/predictions"

    # API configuration
    api_debug: bool = False
    log_level: str = "INFO"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


# Global settings instance
settings = Settings()

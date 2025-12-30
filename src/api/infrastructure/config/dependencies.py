"""
Dependency injection container for FastAPI.

This module wires up the adapters and use cases for dependency injection.
"""
import logging
from functools import lru_cache
from typing import Optional

from ..adapters import (
    FeastFeatureAdapter,
    MLflowModelAdapter,
    ParquetPredictionLogger,
)
from ...application.use_cases import PredictChurnUseCase
from .settings import settings

logger = logging.getLogger(__name__)

# Cached adapter instances
_model_adapter: Optional[MLflowModelAdapter] = None
_feature_adapter: Optional[FeastFeatureAdapter] = None
_logger_adapter: Optional[ParquetPredictionLogger] = None


def get_model_adapter() -> MLflowModelAdapter:
    """Get or create the MLflow model adapter."""
    global _model_adapter
    if _model_adapter is None:
        logger.info("Initializing MLflow model adapter")
        _model_adapter = MLflowModelAdapter(
            tracking_uri=settings.mlflow_tracking_uri
        )
        # Load the production model
        _model_adapter.load_model(
            name=settings.model_name,
            stage=settings.model_stage,
        )
    return _model_adapter


def get_feature_adapter() -> FeastFeatureAdapter:
    """Get or create the Feast feature adapter."""
    global _feature_adapter
    if _feature_adapter is None:
        logger.info("Initializing Feast feature adapter")
        _feature_adapter = FeastFeatureAdapter(
            repo_path=settings.feast_repo_path
        )
    return _feature_adapter


def get_logger_adapter() -> ParquetPredictionLogger:
    """Get or create the prediction logger adapter."""
    global _logger_adapter
    if _logger_adapter is None:
        logger.info("Initializing prediction logger")
        _logger_adapter = ParquetPredictionLogger(
            predictions_path=settings.predictions_path
        )
    return _logger_adapter


def get_predict_use_case() -> PredictChurnUseCase:
    """
    Get the predict churn use case with all dependencies wired.

    This is the main dependency that FastAPI routes will use.
    """
    return PredictChurnUseCase(
        model_adapter=get_model_adapter(),
        feature_adapter=get_feature_adapter(),
        logger_adapter=get_logger_adapter(),
    )


def reset_dependencies() -> None:
    """Reset all cached dependencies. Useful for testing."""
    global _model_adapter, _feature_adapter, _logger_adapter
    _model_adapter = None
    _feature_adapter = None
    _logger_adapter = None

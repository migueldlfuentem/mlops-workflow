"""
MLflow Model Adapter.

Implements the ModelPort interface to load models from MLflow Model Registry
and perform predictions.
"""
import logging
from typing import Any, Optional

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient

from ...domain.entities import ModelMetadata
from ...domain.ports import ModelPort

logger = logging.getLogger(__name__)


class ModelNotLoadedError(Exception):
    """Raised when trying to predict without a loaded model."""
    pass


class MLflowModelAdapter(ModelPort):
    """
    Adapter that implements ModelPort using MLflow.

    This adapter:
    - Loads models from the MLflow Model Registry
    - Caches the loaded model for performance
    - Provides prediction capabilities using sklearn interface
    """

    def __init__(self, tracking_uri: str) -> None:
        """
        Initialize the MLflow adapter.

        Args:
            tracking_uri: The MLflow tracking server URI.
        """
        self._tracking_uri = tracking_uri
        self._model: Optional[Any] = None
        self._metadata: Optional[ModelMetadata] = None
        self._client: Optional[MlflowClient] = None

        # Set MLflow tracking URI
        mlflow.set_tracking_uri(tracking_uri)
        self._client = MlflowClient(tracking_uri=tracking_uri)

    def load_model(self, name: str, stage: str) -> None:
        """
        Load a model from the MLflow Model Registry using aliases.

        Args:
            name: The registered model name.
            stage: The alias to load (e.g., 'Production').
        """
        logger.info(f"Loading model '{name}' with alias '{stage}' from MLflow")

        try:
            # 1. Get model version by alias (e.g., @Production)
            try:
                model_version = self._client.get_model_version_by_alias(name, stage)
            except Exception:
                raise ValueError(f"No model found with name '{name}' and alias '{stage}'")

            # 2. Construct URI for loading
            model_uri = f"models:/{name}@{stage}"

            # 3. Load the model
            self._model = mlflow.sklearn.load_model(model_uri)

            # 4. Store metadata
            self._metadata = ModelMetadata(
                name=name,
                version=model_version.version,
                stage=stage,
                run_id=model_version.run_id,
            )

            logger.info(
                f"Successfully loaded model version {model_version.version} "
                f"(run_id: {model_version.run_id})"
            )

        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise

    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """
        Get prediction probabilities for the input features.

        Args:
            features: DataFrame with feature values.

        Returns:
            Array of shape (n_samples, n_classes) with class probabilities.

        Raises:
            ModelNotLoadedError: If no model has been loaded.
        """
        if self._model is None:
            raise ModelNotLoadedError(
                "No model loaded. Call load_model() first."
            )

        logger.debug(f"Predicting with features: {features.columns.tolist()}")
        return self._model.predict_proba(features)

    def get_metadata(self) -> ModelMetadata:
        """
        Get metadata about the currently loaded model.

        Returns:
            ModelMetadata with name, version, and stage info.

        Raises:
            ModelNotLoadedError: If no model has been loaded.
        """
        if self._metadata is None:
            raise ModelNotLoadedError(
                "No model loaded. Call load_model() first."
            )
        return self._metadata

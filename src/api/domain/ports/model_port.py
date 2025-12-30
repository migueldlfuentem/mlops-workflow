"""
Port (interface) for ML model operations.

This defines the contract that any model adapter must fulfill.
The application layer depends on this abstraction, not on concrete implementations.
"""
from abc import ABC, abstractmethod
from typing import Any

import numpy as np
import pandas as pd

from ..entities import ModelMetadata


class ModelPort(ABC):
    """Abstract interface for model operations."""

    @abstractmethod
    def load_model(self, name: str, stage: str) -> None:
        """
        Load a model from the model registry.

        Args:
            name: The registered model name.
            stage: The model stage (e.g., 'Production', 'Staging').
        """
        pass

    @abstractmethod
    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        """
        Get prediction probabilities for the input features.

        Args:
            features: DataFrame with feature values.

        Returns:
            Array of shape (n_samples, n_classes) with class probabilities.
        """
        pass

    @abstractmethod
    def get_metadata(self) -> ModelMetadata:
        """
        Get metadata about the currently loaded model.

        Returns:
            ModelMetadata with name, version, and stage info.
        """
        pass

"""
Port (interface) for logging predictions.

This defines the contract for logging predictions for monitoring purposes.
"""
from abc import ABC, abstractmethod
from typing import Any


class PredictionLoggerPort(ABC):
    """Abstract interface for prediction logging."""

    @abstractmethod
    def log(
        self,
        customer_id: str,
        features: dict[str, Any],
        prediction: bool,
        probability: float,
    ) -> None:
        """
        Log a prediction for monitoring and drift detection.

        Args:
            customer_id: The customer identifier.
            features: The features used for prediction.
            prediction: The predicted class (True = churn).
            probability: The churn probability.
        """
        pass

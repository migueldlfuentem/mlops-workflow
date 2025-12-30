"""
Parquet Prediction Logger.

Implements the PredictionLoggerPort interface to log predictions
to a parquet file for monitoring with Evidently AI.
"""
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ...domain.ports import PredictionLoggerPort

logger = logging.getLogger(__name__)


class ParquetPredictionLogger(PredictionLoggerPort):
    """
    Adapter that logs predictions to parquet files.

    Predictions are appended to a parquet file for later analysis
    by Evidently AI drift detection.
    """

    def __init__(self, predictions_path: str) -> None:
        """
        Initialize the prediction logger.

        Args:
            predictions_path: Directory path where predictions will be stored.
        """
        self._predictions_path = Path(predictions_path)
        self._predictions_path.mkdir(parents=True, exist_ok=True)
        self._file_path = self._predictions_path / "predictions.parquet"

    def log(
        self,
        customer_id: str,
        features: dict[str, Any],
        prediction: bool,
        probability: float,
    ) -> None:
        """
        Log a prediction to the parquet file.

        Args:
            customer_id: The customer identifier.
            features: The features used for prediction.
            prediction: The predicted class (True = churn).
            probability: The churn probability.
        """
        try:
            # Create a record with all data
            record = {
                "timestamp": datetime.utcnow(),
                "customer_id": customer_id,
                "prediction": prediction,
                "probability": probability,
            }

            # Add features to the record (flatten the feature names)
            for key, value in features.items():
                clean_key = key.split(":")[-1] if ":" in key else key
                record[clean_key] = value

            # Create DataFrame for the new record
            new_df = pd.DataFrame([record])

            # Append to existing file or create new one
            if self._file_path.exists():
                existing_df = pd.read_parquet(self._file_path)
                combined_df = pd.concat([existing_df, new_df], ignore_index=True)
            else:
                combined_df = new_df

            # Write back to parquet
            combined_df.to_parquet(self._file_path, index=False)
            logger.debug(f"Logged prediction for customer '{customer_id}'")

        except Exception as e:
            # Don't fail the prediction if logging fails
            logger.error(f"Failed to log prediction: {e}")

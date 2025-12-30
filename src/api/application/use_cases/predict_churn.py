"""
Use case for predicting customer churn.

This class orchestrates the prediction flow by coordinating between
the model adapter, feature adapter, and prediction logger.
"""
import logging
from typing import Optional

import pandas as pd

from ...domain.entities import PredictionOutput
from ...domain.ports import FeaturePort, ModelPort, PredictionLoggerPort

logger = logging.getLogger(__name__)


class PredictChurnUseCase:
    """
    Use case that predicts whether a customer will churn.

    This follows the Single Responsibility Principle - it only handles
    the orchestration of predicting churn for a single customer.
    """

    # Features to fetch from the feature store
    FEATURE_LIST = [
        "customer_features:tenure_months",
        "customer_features:monthly_charges",
        "customer_features:total_charges",
        "customer_features:contract_type",
        "customer_features:payment_method",
        "customer_features:num_support_tickets",
    ]

    def __init__(
        self,
        model_adapter: ModelPort,
        feature_adapter: FeaturePort,
        logger_adapter: Optional[PredictionLoggerPort] = None,
    ) -> None:
        """
        Initialize the use case with required adapters.

        Args:
            model_adapter: Adapter for model loading and prediction.
            feature_adapter: Adapter for fetching features.
            logger_adapter: Optional adapter for logging predictions.
        """
        self._model = model_adapter
        self._features = feature_adapter
        self._logger = logger_adapter

    def execute(self, customer_id: str) -> PredictionOutput:
        """
        Execute the churn prediction for a customer.

        Args:
            customer_id: The unique identifier for the customer.

        Returns:
            PredictionOutput with the prediction result and metadata.

        Raises:
            FeatureNotFoundError: If features cannot be retrieved.
            Exception: If model prediction fails.
        """
        logger.info(f"Predicting churn for customer: {customer_id}")

        # 1. Fetch features from the feature store
        features_dict = self._features.get_online_features(
            entity_id=customer_id,
            feature_list=self.FEATURE_LIST,
        )
        logger.debug(f"Retrieved features: {features_dict}")

        # 2. Prepare features for prediction
        features_df = self._prepare_features(features_dict)

        # 3. Get prediction from model
        probabilities = self._model.predict_proba(features_df)
        churn_probability = float(probabilities[0, 1])  # Probability of class 1 (churn)
        prediction = churn_probability >= 0.5

        # 4. Get model metadata
        model_metadata = self._model.get_metadata()

        # 5. Log prediction for monitoring (if logger is configured)
        if self._logger is not None:
            self._logger.log(
                customer_id=customer_id,
                features=features_dict,
                prediction=prediction,
                probability=churn_probability,
            )

        # 6. Return the prediction output
        return PredictionOutput(
            customer_id=customer_id,
            churn_probability=churn_probability,
            prediction=prediction,
            model_version=model_metadata.version,
        )

    def _prepare_features(self, features_dict: dict) -> pd.DataFrame:
        """
        Prepare features dictionary as a DataFrame for the model.

        Args:
            features_dict: Dictionary of feature name to value.

        Returns:
            DataFrame with a single row of features.
        """
        # Remove the feature view prefix from feature names
        clean_features = {}
        for key, value in features_dict.items():
            # Remove prefix like "customer_features:" if present
            clean_key = key.split(":")[-1] if ":" in key else key
            clean_features[clean_key] = [value]

        df = pd.DataFrame(clean_features)
        
        # Enforce column order to match training data
        ordered_columns = [f.split(":")[-1] for f in self.FEATURE_LIST]
        
        # Ensure all columns exist (populate with None/Error if missing? Feast should handle this but safety check is good)
        # For now, just reorder. If columns are missing, KeyError will be raised which is fine (better than wrong prediction)
        return df[ordered_columns]

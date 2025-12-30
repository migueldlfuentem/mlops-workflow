"""
Port (interface) for feature store operations.

This defines the contract for fetching features from any feature store.
"""
from abc import ABC, abstractmethod
from typing import Any

class FeaturePort(ABC):
    """Abstract interface for feature store operations."""

    @abstractmethod
    def get_online_features(
        self, entity_id: str, feature_list: list[str]
    ) -> dict[str, Any]:
        """
        Fetch online features for a single entity.

        Args:
            entity_id: The entity identifier (e.g., customer_id).
            feature_list: List of feature names to fetch.

        Returns:
            Dictionary mapping feature names to their values.

        Raises:
            FeatureNotFoundError: If the entity or features are not found.
        """
        pass


# Custom exception for feature retrieval errors
class FeatureNotFoundError(Exception):
    """Raised when features cannot be retrieved for an entity."""
    pass




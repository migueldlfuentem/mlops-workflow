"""
Feast Feature Adapter.

Implements the FeaturePort interface to fetch features from Feast Feature Store.
"""
import logging
from typing import Any

from feast import FeatureStore

from ...domain.ports.feature_port import FeatureNotFoundError, FeaturePort

logger = logging.getLogger(__name__)


class FeastFeatureAdapter(FeaturePort):
    """
    Adapter that implements FeaturePort using Feast.

    This adapter fetches online features from Feast for real-time inference.
    """

    def __init__(self, repo_path: str) -> None:
        """
        Initialize the Feast adapter.

        Args:
            repo_path: Path to the Feast feature repository.
        """
        self._repo_path = repo_path
        self._store: FeatureStore | None = None

    def _get_store(self) -> FeatureStore:
        """Lazy initialization of the FeatureStore."""
        if self._store is None:
            logger.info(f"Initializing Feast FeatureStore from {self._repo_path}")
            self._store = FeatureStore(repo_path=self._repo_path)
        return self._store

    def get_online_features(
        self, entity_id: str, feature_list: list[str]
    ) -> dict[str, Any]:
        """
        Fetch online features for a single entity.

        Args:
            entity_id: The customer identifier.
            feature_list: List of feature names in format "feature_view:feature_name".

        Returns:
            Dictionary mapping feature names to their values.

        Raises:
            FeatureNotFoundError: If the entity or features are not found.
        """
        logger.debug(f"Fetching features for entity: {entity_id}")
        logger.debug(f"Feature list: {feature_list}")

        try:
            store = self._get_store()

            # Fetch online features
            entity_rows = [{"customer_id": entity_id}]
            response = store.get_online_features(
                features=feature_list,
                entity_rows=entity_rows,
            )

            # Convert to dictionary
            feature_dict = response.to_dict()

            # Extract values (first element since we have a single entity)
            result = {}
            for key, values in feature_dict.items():
                if key != "customer_id":  # Skip the entity key
                    value = values[0] if values else None
                    if value is None:
                        logger.warning(f"Feature '{key}' is None for entity '{entity_id}'")
                    result[key] = value

            logger.debug(f"Retrieved features: {result}")
            return result

        except Exception as e:
            logger.error(f"Failed to fetch features for entity '{entity_id}': {e}")
            raise FeatureNotFoundError(
                f"Could not retrieve features for customer '{entity_id}': {e}"
            ) from e

"""
Script to promote a registered model to Production stage.
"""
import logging
import os
import sys

import mlflow
from mlflow.tracking import MlflowClient

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def promote_model(model_name: str, version: str = None) -> None:
    """
    Promote a model version to Production stage.
    
    If version is None, promotes the latest version.
    """
    client = MlflowClient()
    
    if version is None:
        # Get latest version
        versions = client.search_model_versions(f"name='{model_name}'")
        if not versions:
            logger.error(f"No versions found for model '{model_name}'")
            sys.exit(1)
            
        # Sort by version number (descending)
        versions.sort(key=lambda x: int(x.version), reverse=True)
        target_version = versions[0]
        version = target_version.version
        logger.info(f"Selected latest version: {version}")
    
    logger.info(f"Promoting model '{model_name}' version {version} to Production")
    
    # Set "Production" alias
    client.set_registered_model_alias(
        name=model_name,
        alias="Production",
        version=version
    )
    
    logger.info("Promotion complete!")


def main():
    # Configuration
    mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    model_name = os.getenv("MODEL_NAME", "churn_classifier")
    
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    logger.info(f"MLflow tracking URI: {mlflow_tracking_uri}")
    
    # Optional: Allow passing version as argument
    version = sys.argv[1] if len(sys.argv) > 1 else None
    
    promote_model(model_name, version)


if __name__ == "__main__":
    main()

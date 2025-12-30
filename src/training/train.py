"""
Main training script for the churn prediction model.

This script:
1. Fetches features from Feast using get_historical_features
2. Preprocesses the data
3. Trains a RandomForestClassifier
4. Evaluates the model
5. Logs everything to MLflow with model signature
6. Registers the model in the Model Registry
"""
import logging
import os
import tempfile
from datetime import datetime
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd
from feast import FeatureStore
from mlflow.models.signature import infer_signature
from sklearn.ensemble import RandomForestClassifier

from .preprocess import preprocess_data
from .evaluate import (
    compute_metrics,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curve,
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Feature list for training
FEATURE_LIST = [
    "customer_features:tenure_months",
    "customer_features:monthly_charges",
    "customer_features:total_charges",
    "customer_features:contract_type",
    "customer_features:payment_method",
    "customer_features:num_support_tickets",
]


def create_entity_df(store: FeatureStore) -> pd.DataFrame:
    """
    Create entity DataFrame for fetching historical features.

    This uses the customer data source to get entity IDs and timestamps.
    """
    # Load the raw data to get entity IDs
    data_path = Path(store.repo_path) / "data" / "customers.parquet"
    df = pd.read_parquet(data_path)

    # Create entity DataFrame with required columns
    entity_df = df[["customer_id", "event_timestamp"]].copy()
    return entity_df


def fetch_training_data(store: FeatureStore) -> pd.DataFrame:
    """
    Fetch historical features from Feast for training.

    Args:
        store: Feast FeatureStore instance.

    Returns:
        DataFrame with features and target.
    """
    logger.info("Fetching historical features from Feast")

    # Create entity DataFrame
    entity_df = create_entity_df(store)
    logger.info(f"Entity DataFrame has {len(entity_df)} samples")

    # Fetch historical features - following the Feast protocol
    training_df = store.get_historical_features(
        entity_df=entity_df,
        features=FEATURE_LIST,
    ).to_df()

    # Load target labels from raw data
    data_path = Path(store.repo_path) / "data" / "customers.parquet"
    raw_df = pd.read_parquet(data_path)

    # Merge target with features
    training_df = training_df.merge(
        raw_df[["customer_id", "churn"]],
        on="customer_id",
        how="left",
    )

    logger.info(f"Training data shape: {training_df.shape}")
    return training_df


def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = 100,
    max_depth: int = 10,
    random_state: int = 42,
) -> RandomForestClassifier:
    """
    Train a RandomForestClassifier.

    Args:
        X_train: Training features.
        y_train: Training labels.
        n_estimators: Number of trees in the forest.
        max_depth: Maximum depth of trees.
        random_state: Random seed.

    Returns:
        Trained RandomForestClassifier.
    """
    logger.info("Training RandomForestClassifier")

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    logger.info("Model training complete")
    return model


def main():
    """Main training pipeline."""
    # Configuration
    mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    feast_repo_path = os.getenv("FEAST_REPO_PATH", "feature_repo")
    model_name = os.getenv("MODEL_NAME", "churn_classifier")

    # Hyperparameters
    n_estimators = int(os.getenv("N_ESTIMATORS", "100"))
    max_depth = int(os.getenv("MAX_DEPTH", "10"))
    test_size = float(os.getenv("TEST_SIZE", "0.2"))
    random_state = int(os.getenv("RANDOM_STATE", "42"))

    # Set MLflow tracking URI
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment("churn_prediction")

    logger.info(f"MLflow tracking URI: {mlflow_tracking_uri}")
    logger.info(f"Feast repo path: {feast_repo_path}")

    # Initialize Feast
    store = FeatureStore(repo_path=feast_repo_path)

    # Fetch training data from Feast
    training_df = fetch_training_data(store)

    # Preprocess data
    X_train, X_test, y_train, y_test = preprocess_data(
        training_df,
        target_column="churn",
        test_size=test_size,
        random_state=random_state,
    )

    # Start MLflow run
    run_name = f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    with mlflow.start_run(run_name=run_name) as run:
        logger.info(f"MLflow run ID: {run.info.run_id}")

        # Set tags
        mlflow.set_tag("algorithm", "random_forest")
        mlflow.set_tag("task", "classification")
        mlflow.set_tag("feature_store", "feast")

        # Log parameters
        mlflow.log_params({
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "test_size": test_size,
            "random_state": random_state,
            "n_features": X_train.shape[1],
            "n_train_samples": len(X_train),
            "n_test_samples": len(X_test),
        })

        # Train model
        model = train_model(
            X_train, y_train,
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=random_state,
        )

        # Evaluate model
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        metrics = compute_metrics(y_test.values, y_pred, y_proba)

        # Log metrics to MLflow
        mlflow.log_metrics(metrics)

        # Generate and log plots
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            # Confusion matrix
            cm_path = plot_confusion_matrix(y_test.values, y_pred, tmp_path)
            mlflow.log_artifact(str(cm_path))

            # ROC curve
            roc_path = plot_roc_curve(y_test.values, y_proba, tmp_path)
            mlflow.log_artifact(str(roc_path))

            # Feature importance
            fi_path = plot_feature_importance(
                model, X_train.columns.tolist(), tmp_path
            )
            mlflow.log_artifact(str(fi_path))

            # Save training data info for Evidently baseline
            baseline_info = {
                "feature_columns": X_train.columns.tolist(),
                "training_date": datetime.now().isoformat(),
                "n_samples": len(X_train),
            }
            baseline_path = tmp_path / "baseline_info.json"
            import json
            with open(baseline_path, "w") as f:
                json.dump(baseline_info, f, indent=2)
            mlflow.log_artifact(str(baseline_path))

            # Save training data as baseline for Evidently
            X_train_baseline = X_train.copy()
            X_train_baseline["churn"] = y_train.values
            baseline_data_path = tmp_path / "training_baseline.parquet"
            X_train_baseline.to_parquet(baseline_data_path, index=False)
            mlflow.log_artifact(str(baseline_data_path))

        # Log model with signature
        signature = infer_signature(X_train, y_pred)
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            signature=signature,
            registered_model_name=model_name,
        )

        logger.info(f"Model registered as '{model_name}'")
        logger.info(f"Run ID: {run.info.run_id}")
        logger.info("Training pipeline complete!")


if __name__ == "__main__":
    main()

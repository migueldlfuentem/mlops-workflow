"""
Data Drift Detection Report using Evidently AI.

This script compares the training baseline with current predictions
to detect data drift and model performance degradation.
"""
import logging
import os
import json
from datetime import datetime
from pathlib import Path

import mlflow
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
from evidently.ui.workspace import Workspace
from evidently.sdk.models import ProjectModel, DashboardPanelPlot, PanelMetric

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Drift thresholds from monitoring rules
DRIFT_PVALUE_THRESHOLD = 0.05
DRIFT_FEATURE_PERCENTAGE_THRESHOLD = 0.30
MIN_SAMPLES_FOR_DRIFT = 100  # Minimum samples required for reliable drift detection

# Evidently UI configuration
EVIDENTLY_PROJECT_NAME = "Churn Model Monitoring"


def setup_dashboard(project) -> None:
    """
    Set up dashboard panels for the monitoring project.
    
    Args:
        project: Evidently Project object
    """
    dashboard = project.dashboard
    
    # Clear any existing configuration
    try:
        dashboard.clear_dashboard()
    except Exception:
        pass  # Dashboard might be empty
    
    # Add Data Drift tab with panels
    dashboard.add_panel(
        DashboardPanelPlot(
            title="Drifted Columns Count",
            subtitle="Number of features with detected drift over time",
            values=[
                PanelMetric(
                    metric="DriftedColumnsCount",
                    legend="Count",
                    metric_labels={"value_type": "count"},
                ),
            ],
        ),
        tab="Data Drift",
        create_if_not_exists=True,
    )
    
    dashboard.add_panel(
        DashboardPanelPlot(
            title="Drift Share",
            subtitle="Percentage of features with detected drift",
            values=[
                PanelMetric(
                    metric="DriftedColumnsCount",
                    legend="Share",
                    metric_labels={"value_type": "share"},
                ),
            ],
        ),
        tab="Data Drift",
    )
    
    # Add Data Quality tab with panels
    dashboard.add_panel(
        DashboardPanelPlot(
            title="Row Count",
            subtitle="Number of samples in each batch",
            values=[
                PanelMetric(
                    metric="RowCount",
                    legend="Rows",
                ),
            ],
        ),
        tab="Data Quality",
        create_if_not_exists=True,
    )
    
    dashboard.add_panel(
        DashboardPanelPlot(
            title="Missing Values",
            subtitle="Total missing values in dataset",
            values=[
                PanelMetric(
                    metric="DatasetMissingValueCount",
                    legend="Count",
                    metric_labels={"value_type": "count"},
                ),
            ],
        ),
        tab="Data Quality",
    )
    
    dashboard.add_panel(
        DashboardPanelPlot(
            title="Duplicated Rows",
            subtitle="Number of duplicate rows",
            values=[
                PanelMetric(
                    metric="DuplicatedRowCount",
                    legend="Duplicates",
                ),
            ],
        ),
        tab="Data Quality",
    )
    
    logger.info("Dashboard configured with Data Drift and Data Quality tabs")


def load_baseline_data(mlflow_tracking_uri: str, model_name: str) -> pd.DataFrame:
    """
    Load the training baseline data from MLflow artifacts.

    Args:
        mlflow_tracking_uri: MLflow tracking server URI.
        model_name: Registered model name.

    Returns:
        Training baseline DataFrame.
    """
    mlflow.set_tracking_uri(mlflow_tracking_uri)
    client = mlflow.tracking.MlflowClient()

    # Try to get model by alias first (MLflow 2.x), fallback to stages for compatibility
    try:
        model_version = client.get_model_version_by_alias(model_name, "champion")
        logger.info(f"Found model version {model_version.version} with 'champion' alias")
    except Exception:
        logger.warning("No 'champion' alias found, falling back to Production stage")
        versions = client.get_latest_versions(model_name, stages=["Production"])
        if not versions:
            logger.warning("No production model found, checking for any version")
            versions = client.get_latest_versions(model_name)
        if not versions:
            raise ValueError(f"No model found with name: {model_name}")
        model_version = versions[0]


    run_id = model_version.run_id

    logger.info(f"Loading baseline from run: {run_id}")

    # Download the baseline artifact
    artifact_path = client.download_artifacts(run_id, "training_baseline.parquet")
    baseline_df = pd.read_parquet(artifact_path)

    logger.info(f"Loaded baseline with {len(baseline_df)} samples")
    return baseline_df


def load_current_predictions(predictions_path: str) -> pd.DataFrame:
    """
    Load current predictions from the predictions log.

    Args:
        predictions_path: Path to the predictions directory.

    Returns:
        DataFrame with current predictions.
    """
    predictions_file = Path(predictions_path) / "predictions.parquet"

    if not predictions_file.exists():
        raise FileNotFoundError(f"Predictions file not found: {predictions_file}")

    current_df = pd.read_parquet(predictions_file)
    logger.info(f"Loaded {len(current_df)} current predictions")

    return current_df


def generate_drift_report(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    output_path: Path,
) -> dict:
    """
    Generate Evidently data drift report.

    Args:
        reference_data: Training baseline data.
        current_data: Current prediction data.
        output_path: Directory to save reports.

    Returns:
        Dictionary with drift detection results.
    """
    logger.info("Generating data drift report")

    # Validate minimum sample size for reliable drift detection
    if len(current_data) < MIN_SAMPLES_FOR_DRIFT:
        logger.warning(
            f"Insufficient samples ({len(current_data)}) for reliable drift detection. "
            f"Minimum required: {MIN_SAMPLES_FOR_DRIFT}"
        )
        return {
            "timestamp": datetime.now().isoformat(),
            "status": "INSUFFICIENT_SAMPLES",
            "n_current_samples": len(current_data),
            "min_required": MIN_SAMPLES_FOR_DRIFT,
        }

    # Align columns between reference and current data
    feature_columns = [
        col for col in reference_data.columns
        if col not in ["churn", "customer_id", "timestamp", "prediction", "probability"]
    ]

    # Filter to common columns
    common_cols = [col for col in feature_columns if col in current_data.columns]
    logger.info(f"Analyzing {len(common_cols)} features for drift")

    reference_subset = reference_data[common_cols].copy()
    current_subset = current_data[common_cols].copy()

    # Coerce current data types to match reference data types
    for col in common_cols:
        try:
            ref_dtype = reference_subset[col].dtype
            
            # Handle NA values before type coercion
            if current_subset[col].isna().any():
                if pd.api.types.is_numeric_dtype(ref_dtype):
                    # Fill numeric columns with median from reference
                    fill_value = reference_subset[col].median()
                    current_subset[col] = current_subset[col].fillna(fill_value)
                else:
                    # Fill categorical columns with mode from reference
                    fill_value = reference_subset[col].mode().iloc[0] if len(reference_subset[col].mode()) > 0 else ""
                    current_subset[col] = current_subset[col].fillna(fill_value)
                logger.info(f"Filled NA values in '{col}' with {fill_value}")
            
            current_subset[col] = current_subset[col].astype(ref_dtype)
        except (ValueError, TypeError) as e:
            logger.warning(f"Could not coerce column '{col}' to {reference_subset[col].dtype}: {e}")

    # Generate drift report with data quality metrics
    drift_report = Report(metrics=[
        DataDriftPreset(),
        DataSummaryPreset(),
    ])

    # run() returns a Snapshot object
    snapshot = drift_report.run(
        current_data=current_subset,
        reference_data=reference_subset,
    )

    # Save HTML report
    report_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = output_path / f"drift_report_{report_timestamp}.html"
    snapshot.save_html(str(report_path))
    logger.info(f"Saved drift report to {report_path}")

    # Push snapshot to Evidently UI workspace
    evidently_workspace_path = os.getenv("EVIDENTLY_WORKSPACE", "/app/evidently_workspace")
    try:
        workspace = Workspace.create(evidently_workspace_path)
        
        # Get or create project
        projects = workspace.search_project(EVIDENTLY_PROJECT_NAME)
        if projects:
            project = projects[0]
            logger.info(f"Found existing Evidently project: {project.name} (ID: {project.id})")
        else:
            project = workspace.create_project(
                name=EVIDENTLY_PROJECT_NAME,
                description="Drift detection and data quality monitoring for churn prediction model",
            )
            logger.info(f"Created new Evidently project: {project.name} (ID: {project.id})")
            
            # Set up dashboard for new project
            setup_dashboard(project)
        
        # Add snapshot to project with a descriptive name
        snapshot_name = f"Drift Report {report_timestamp}"
        snapshot.set_name(snapshot_name)
        snapshot_ref = workspace.add_run(project.id, snapshot)
        logger.info(f"Pushed snapshot to Evidently UI: {snapshot_ref.id}")
    except Exception as e:
        logger.warning(f"Could not push snapshot to Evidently UI: {e}")

    # Extract drift metrics from new Evidently API structure
    report_dict = snapshot.dict()
    metrics = report_dict.get("metrics", [])
    
    # Find DriftedColumnsCount metric for overall drift statistics
    drift_share = 0.0
    drift_detected = False
    for metric in metrics:
        if "DriftedColumnsCount" in metric.get("metric_name", ""):
            value = metric.get("value", {})
            drift_share = value.get("share", 0.0)
            drift_detected = value.get("count", 0) > 0
            break
    
    # Extract feature-level drift details from ValueDrift metrics
    drifted_features = []
    for metric in metrics:
        metric_name = metric.get("metric_name", "")
        if "ValueDrift" in metric_name:
            config = metric.get("config", {})
            column = config.get("column", "")
            method = config.get("method", "")
            threshold = config.get("threshold", DRIFT_PVALUE_THRESHOLD)
            p_value = metric.get("value", 1.0)
            
            # Drift is detected when p-value < threshold
            if p_value < threshold:
                drifted_features.append({
                    "feature": column,
                    "p_value": float(p_value),
                    "threshold": threshold,
                    "stattest_name": method,
                })
    
    # Update drift_detected if we found drifted features
    if len(drifted_features) > 0:
        drift_detected = True
        drift_share = len(drifted_features) / len(common_cols) if len(common_cols) > 0 else 0.0

    results = {
        "timestamp": datetime.now().isoformat(),
        "drift_detected": drift_detected,
        "drift_share": drift_share,
        "n_features_analyzed": len(common_cols),
        "n_features_drifted": len(drifted_features),
        "drifted_features": drifted_features,
        "n_reference_samples": len(reference_data),
        "n_current_samples": len(current_data),
        "report_path": str(report_path),
    }

    # Check against thresholds
    if drift_share > DRIFT_FEATURE_PERCENTAGE_THRESHOLD:
        logger.warning(
            f"ALERT: Data drift detected in {drift_share*100:.1f}% of features "
            f"(threshold: {DRIFT_FEATURE_PERCENTAGE_THRESHOLD*100:.1f}%)"
        )
        results["alert"] = "DRIFT_DETECTED"
        results["recommendation"] = "Consider re-training the model"
    else:
        logger.info(f"✓ No significant drift detected (drift share: {drift_share*100:.1f}%)")
        results["alert"] = "OK"

    # Save results as JSON
    results_path = output_path / f"drift_results_{report_timestamp}.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved drift results to {results_path}")

    return results


def main():
    """Main monitoring pipeline."""
    # Configuration
    mlflow_tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    predictions_path = os.getenv("PREDICTIONS_PATH", "/data/predictions")
    reports_path = os.getenv("REPORTS_PATH", "reports")
    model_name = os.getenv("MODEL_NAME", "churn_classifier")

    output_path = Path(reports_path)
    output_path.mkdir(parents=True, exist_ok=True)

    logger.info("Starting drift detection pipeline")
    logger.info(f"MLflow tracking URI: {mlflow_tracking_uri}")
    logger.info(f"Predictions path: {predictions_path}")

    try:
        # Load baseline data from MLflow
        baseline_df = load_baseline_data(mlflow_tracking_uri, model_name)

        # Load current predictions
        current_df = load_current_predictions(predictions_path)

        # Generate drift report
        results = generate_drift_report(baseline_df, current_df, output_path)

        logger.info("Drift detection complete!")
        logger.info(f"Results: {json.dumps(results, indent=2)}")

        return results

    except FileNotFoundError as e:
        logger.error(f"Data not found: {e}")
        logger.info("Skipping drift detection - waiting for more predictions")
        return {"status": "SKIPPED", "reason": str(e)}

    except Exception as e:
        logger.error(f"Drift detection failed: {e}")
        raise


if __name__ == "__main__":
    main()

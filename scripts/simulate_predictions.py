"""
Simulate Predictions Script.

Generates sample predictions by calling the API endpoint multiple times
with random customer IDs to populate the predictions log for drift detection testing.

Supports drift simulation modes for testing monitoring:
- Normal: Standard predictions with no drift
- Drift: Generates data with shifted distributions to trigger drift detection
- Duplicates: Adds duplicate rows to test data quality metrics
"""
import argparse
import logging
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Default configuration
DEFAULT_API_URL = "http://localhost:8000"
DEFAULT_NUM_PREDICTIONS = 150
DEFAULT_PREDICTIONS_PATH = "/data/predictions"


def generate_customer_ids(count: int) -> list[str]:
    """Generate a list of customer IDs based on the generated data range."""
    # Customer IDs are in format "CUST00001" to "CUST01000" (1-1000)
    return [f"CUST{random.randint(1, 1000):05d}" for _ in range(count)]


def make_prediction(api_url: str, customer_id: str) -> dict | None:
    """
    Call the prediction API for a given customer.
    
    Args:
        api_url: Base URL of the prediction API.
        customer_id: Customer identifier.
    
    Returns:
        Prediction response dict or None if failed.
    """
    endpoint = f"{api_url}/api/v1/predict"
    try:
        response = requests.post(
            endpoint,
            json={"customer_id": customer_id},
            timeout=10,
        )
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to get prediction for {customer_id}: {e}")
        return None


def generate_drifted_data(num_samples: int, drift_intensity: float = 0.5) -> pd.DataFrame:
    """
    Generate synthetic data with drift compared to the training distribution.
    
    Args:
        num_samples: Number of samples to generate.
        drift_intensity: How much to shift distributions (0.0-1.0).
    
    Returns:
        DataFrame with drifted feature data.
    """
    logger.info(f"Generating {num_samples} samples with drift (intensity: {drift_intensity})")
    
    np.random.seed(int(time.time()))
    
    # Original distributions (from training):
    # - tenure_months: 1-72 months, roughly uniform
    # - monthly_charges: 20-120, normal distribution
    # - total_charges: tenure * monthly (roughly)
    # - contract_type: 0, 1, 2 (encoded)
    # - payment_method: 0, 1, 2, 3 (encoded)
    # - num_support_tickets: 0-7, Poisson-like
    
    # DRIFTED distributions (shifted):
    # - tenure_months: shifted towards higher values (older customers)
    tenure_months = np.clip(
        np.random.normal(50 + 15 * drift_intensity, 15, num_samples),  # Shifted mean
        1, 72
    ).astype(int)
    
    # - monthly_charges: shifted higher (price increase scenario)
    monthly_charges = np.clip(
        np.random.normal(85 + 20 * drift_intensity, 25, num_samples),  # Higher mean
        20, 150
    )
    
    # - total_charges: derived
    total_charges = tenure_months * monthly_charges * np.random.uniform(0.8, 1.2, num_samples)
    
    # - contract_type: shifted towards short-term contracts (0)
    contract_weights = [0.6 + 0.2 * drift_intensity, 0.25 - 0.1 * drift_intensity, 0.15 - 0.1 * drift_intensity]
    contract_type = np.random.choice([0, 1, 2], size=num_samples, p=contract_weights)
    
    # - payment_method: shifted distribution
    payment_weights = [0.4 + 0.1 * drift_intensity, 0.25, 0.2 - 0.05 * drift_intensity, 0.15 - 0.05 * drift_intensity]
    payment_method = np.random.choice([0, 1, 2, 3], size=num_samples, p=payment_weights)
    
    # - num_support_tickets: more support tickets (quality issues)
    num_support_tickets = np.clip(
        np.random.poisson(3.5 + 2 * drift_intensity, num_samples),  # Higher mean
        0, 10
    )
    
    # Generate predictions (higher churn for drifted data)
    churn_prob = 0.4 + 0.2 * drift_intensity  # Higher churn in drifted data
    predictions = np.random.random(num_samples) < churn_prob
    probabilities = np.where(predictions, 
                             np.random.uniform(0.55, 0.95, num_samples),
                             np.random.uniform(0.05, 0.45, num_samples))
    
    df = pd.DataFrame({
        "customer_id": [f"CUST{i:05d}" for i in np.random.randint(1, 1000, num_samples)],
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges.round(2),
        "total_charges": total_charges.round(2),
        "contract_type": contract_type,
        "payment_method": payment_method,
        "num_support_tickets": num_support_tickets,
        "prediction": predictions.astype(int),
        "probability": probabilities.round(4),
        "timestamp": pd.Timestamp.now(),  # Use pandas Timestamp for parquet compatibility
    })
    
    return df


def add_duplicates(df: pd.DataFrame, duplicate_ratio: float = 0.1) -> pd.DataFrame:
    """
    Add duplicate rows to a DataFrame.
    
    Args:
        df: Input DataFrame.
        duplicate_ratio: Fraction of rows to duplicate (0.0-1.0).
    
    Returns:
        DataFrame with duplicate rows added.
    """
    num_duplicates = int(len(df) * duplicate_ratio)
    logger.info(f"Adding {num_duplicates} duplicate rows ({duplicate_ratio*100:.1f}%)")
    
    if num_duplicates > 0:
        # Select random rows to duplicate
        duplicate_indices = np.random.choice(df.index, size=num_duplicates, replace=True)
        duplicates = df.loc[duplicate_indices].copy()
        df = pd.concat([df, duplicates], ignore_index=True)
    
    return df


def save_predictions(df: pd.DataFrame, predictions_path: str):
    """
    Save predictions to the predictions parquet file.
    
    Args:
        df: DataFrame with predictions.
        predictions_path: Directory to save predictions.
    
    Raises:
        FileNotFoundError: If the parent directory doesn't exist (volume not mounted).
    """
    output_path = Path(predictions_path)
    
    # Validate that the parent path exists (e.g., /data should exist if volume is mounted)
    if not output_path.parent.exists() and str(output_path.parent) != "/":
        raise FileNotFoundError(
            f"Parent directory '{output_path.parent}' does not exist. "
            f"Make sure the predictions volume is mounted correctly."
        )
    
    output_path.mkdir(parents=True, exist_ok=True)
    
    predictions_file = output_path / "predictions.parquet"
    
    # Append to existing file if it exists
    if predictions_file.exists():
        existing_df = pd.read_parquet(predictions_file)
        # Ensure timestamp column types match
        if "timestamp" in existing_df.columns and "timestamp" in df.columns:
            existing_df["timestamp"] = pd.to_datetime(existing_df["timestamp"])
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = pd.concat([existing_df, df], ignore_index=True)
        logger.info(f"Appending to existing predictions (total: {len(df)} rows)")
    
    df.to_parquet(predictions_file, index=False)
    logger.info(f"Saved predictions to {predictions_file}")


def simulate_predictions(
    api_url: str,
    num_predictions: int,
    delay_ms: int = 100,
) -> dict:
    """
    Simulate multiple predictions by calling the API.
    
    Args:
        api_url: Base URL of the prediction API.
        num_predictions: Number of predictions to simulate.
        delay_ms: Delay between requests in milliseconds.
    
    Returns:
        Summary statistics of the simulation.
    """
    logger.info(f"Starting prediction simulation: {num_predictions} predictions")
    logger.info(f"API URL: {api_url}")
    
    customer_ids = generate_customer_ids(num_predictions)
    
    successful = 0
    failed = 0
    churn_predictions = 0
    
    for i, customer_id in enumerate(customer_ids, 1):
        result = make_prediction(api_url, customer_id)
        
        if result:
            successful += 1
            if result.get("prediction", False):
                churn_predictions += 1
            
            if i % 10 == 0:
                logger.info(f"Progress: {i}/{num_predictions} predictions completed")
        else:
            failed += 1
        
        # Small delay to avoid overwhelming the API
        if delay_ms > 0:
            time.sleep(delay_ms / 1000)
    
    summary = {
        "total_attempted": num_predictions,
        "successful": successful,
        "failed": failed,
        "churn_predictions": churn_predictions,
        "no_churn_predictions": successful - churn_predictions,
    }
    
    logger.info("=" * 50)
    logger.info("Simulation Complete!")
    logger.info(f"  Total attempted: {summary['total_attempted']}")
    logger.info(f"  Successful: {summary['successful']}")
    logger.info(f"  Failed: {summary['failed']}")
    logger.info(f"  Churn predictions: {summary['churn_predictions']}")
    logger.info(f"  No churn predictions: {summary['no_churn_predictions']}")
    logger.info("=" * 50)
    
    return summary


def simulate_drifted_predictions(
    predictions_path: str,
    num_samples: int,
    drift_intensity: float = 0.5,
    duplicate_ratio: float = 0.0,
) -> dict:
    """
    Generate drifted predictions directly (without API) for testing monitoring.
    
    Args:
        predictions_path: Path to save predictions.
        num_samples: Number of samples to generate.
        drift_intensity: How much drift to introduce (0.0-1.0).
        duplicate_ratio: Fraction of duplicate rows to add (0.0-1.0).
    
    Returns:
        Summary statistics.
    """
    logger.info("=" * 50)
    logger.info("Drift Simulation Mode")
    logger.info(f"  Samples: {num_samples}")
    logger.info(f"  Drift intensity: {drift_intensity}")
    logger.info(f"  Duplicate ratio: {duplicate_ratio}")
    logger.info("=" * 50)
    
    # Generate drifted data
    df = generate_drifted_data(num_samples, drift_intensity)
    
    # Add duplicates if requested
    if duplicate_ratio > 0:
        df = add_duplicates(df, duplicate_ratio)
    
    # Save to predictions file
    save_predictions(df, predictions_path)
    
    summary = {
        "total_generated": len(df),
        "drift_intensity": drift_intensity,
        "duplicates_added": int(num_samples * duplicate_ratio),
        "churn_predictions": int(df["prediction"].sum()),
    }
    
    logger.info("=" * 50)
    logger.info("Drift Simulation Complete!")
    logger.info(f"  Total samples: {summary['total_generated']}")
    logger.info(f"  Drift intensity: {summary['drift_intensity']}")
    logger.info(f"  Duplicates added: {summary['duplicates_added']}")
    logger.info(f"  Churn predictions: {summary['churn_predictions']}")
    logger.info("=" * 50)
    
    return summary


def main():
    parser = argparse.ArgumentParser(
        description="Simulate predictions to populate the predictions log for drift detection."
    )
    parser.add_argument(
        "--api-url",
        default=DEFAULT_API_URL,
        help=f"API base URL (default: {DEFAULT_API_URL})",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_NUM_PREDICTIONS,
        help=f"Number of predictions to simulate (default: {DEFAULT_NUM_PREDICTIONS})",
    )
    parser.add_argument(
        "--delay",
        type=int,
        default=100,
        help="Delay between requests in milliseconds (default: 100)",
    )
    parser.add_argument(
        "--drift",
        action="store_true",
        help="Generate drifted data directly (bypasses API)",
    )
    parser.add_argument(
        "--drift-intensity",
        type=float,
        default=0.5,
        help="Drift intensity from 0.0 (none) to 1.0 (extreme) (default: 0.5)",
    )
    parser.add_argument(
        "--duplicates",
        type=float,
        default=0.0,
        help="Ratio of duplicate rows to add, 0.0-1.0 (default: 0.0)",
    )
    parser.add_argument(
        "--predictions-path",
        default=DEFAULT_PREDICTIONS_PATH,
        help=f"Path to predictions directory (default: {DEFAULT_PREDICTIONS_PATH})",
    )
    
    args = parser.parse_args()
    
    # Drift mode: generate data directly without API
    if args.drift or args.duplicates > 0:
        summary = simulate_drifted_predictions(
            predictions_path=args.predictions_path,
            num_samples=args.count,
            drift_intensity=args.drift_intensity,
            duplicate_ratio=args.duplicates,
        )
        logger.info("\nNow run drift detection with: make monitor")
        return
    
    # Normal mode: call prediction API
    try:
        health_check = requests.get(f"{args.api_url}/health", timeout=5)
        if health_check.status_code != 200:
            logger.warning("API health check returned non-200 status")
    except requests.exceptions.RequestException:
        logger.error(f"Cannot reach API at {args.api_url}. Is the API running?")
        logger.info("Start the API with: make serve")
        sys.exit(1)
    
    # Run simulation
    summary = simulate_predictions(
        api_url=args.api_url,
        num_predictions=args.count,
        delay_ms=args.delay,
    )
    
    if summary["failed"] > 0:
        sys.exit(1)
    
    logger.info("\nNow you can run drift detection with: make monitor")


if __name__ == "__main__":
    main()


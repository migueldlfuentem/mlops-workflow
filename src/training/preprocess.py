"""
Preprocessing utilities for the churn prediction model.

This module contains functions for data cleaning, feature engineering,
and train/test splitting.
"""
import logging
from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

logger = logging.getLogger(__name__)


def preprocess_data(
    df: pd.DataFrame,
    target_column: str = "churn",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Preprocess the training data.

    Args:
        df: Raw DataFrame with features and target.
        target_column: Name of the target column.
        test_size: Proportion of data to use for testing.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test).
    """
    logger.info(f"Preprocessing data with {len(df)} samples")

    # Separate features and target
    X = df.drop(columns=[target_column, "customer_id", "event_timestamp"], errors="ignore")
    y = df[target_column]

    # Handle categorical columns
    categorical_cols = X.select_dtypes(include=["object"]).columns
    for col in categorical_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        logger.debug(f"Encoded categorical column: {col}")

    # Handle missing values
    X = X.fillna(X.median(numeric_only=True))

    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    logger.info(f"Class distribution - Train: {y_train.value_counts().to_dict()}")

    return X_train, X_test, y_train, y_test


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Scale numerical features using StandardScaler.

    Args:
        X_train: Training features.
        X_test: Test features.

    Returns:
        Tuple of (scaled X_train, scaled X_test, fitted scaler).
    """
    scaler = StandardScaler()

    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )

    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )

    return X_train_scaled, X_test_scaled, scaler

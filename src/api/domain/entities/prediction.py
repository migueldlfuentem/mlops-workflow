"""
Domain entities for the prediction API.

These are Pydantic models with no external dependencies beyond pydantic.
"""
from typing import Optional

from pydantic import BaseModel, Field


class PredictionInput(BaseModel):
    """Input data for a churn prediction request."""

    customer_id: str = Field(..., min_length=1, description="Unique customer identifier")

    class Config:
        frozen = True


class PredictionOutput(BaseModel):
    """Output data from a churn prediction."""

    customer_id: str = Field(..., description="The customer identifier")
    churn_probability: float = Field(
        ..., ge=0.0, le=1.0, description="Probability of churn"
    )
    prediction: bool = Field(..., description="True = customer will churn")
    model_version: str = Field(..., description="Model version used for prediction")

    class Config:
        frozen = True


class ModelMetadata(BaseModel):
    """Metadata about a loaded model."""

    name: str = Field(..., description="Registered model name")
    version: str = Field(..., description="Model version")
    stage: str = Field(..., description="Model stage (e.g., Production)")
    run_id: Optional[str] = Field(None, description="MLflow run ID")

    class Config:
        frozen = True


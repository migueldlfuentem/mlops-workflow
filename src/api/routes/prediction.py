"""
Prediction routes for the churn prediction API.
"""
from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, Field

from ..application.use_cases import PredictChurnUseCase
from ..domain.ports.feature_port import FeatureNotFoundError
from ..infrastructure.adapters.mlflow_model_adapter import ModelNotLoadedError
from ..infrastructure.config.dependencies import get_predict_use_case

router = APIRouter(prefix="/api/v1", tags=["predictions"])


# Request/Response models for the API
class PredictionRequest(BaseModel):
    """Request body for prediction endpoint."""

    customer_id: str = Field(
        ...,
        description="Unique identifier for the customer",
        min_length=1,
        examples=["CUST001"],
    )


class PredictionResponse(BaseModel):
    """Response body for prediction endpoint."""

    customer_id: str = Field(..., description="The customer identifier")
    churn_probability: float = Field(
        ...,
        description="Probability that the customer will churn (0-1)",
        ge=0.0,
        le=1.0,
    )
    prediction: bool = Field(
        ...,
        description="Predicted churn status (True = will churn)",
    )
    model_version: str = Field(..., description="Version of the model used")


class ErrorResponse(BaseModel):
    """Error response body."""

    detail: str = Field(..., description="Error message")


@router.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Customer not found"},
        503: {"model": ErrorResponse, "description": "Model not available"},
    },
    summary="Predict Customer Churn",
    description="Predict whether a customer will churn based on their features.",
)
def predict(
    request: PredictionRequest,
    use_case: PredictChurnUseCase = Depends(get_predict_use_case),
) -> PredictionResponse:
    """
    Predict customer churn.

    This endpoint:
    1. Fetches customer features from Feast Feature Store
    2. Runs the prediction using the production model from MLflow
    3. Logs the prediction for monitoring
    4. Returns the churn probability and prediction
    """
    try:
        result = use_case.execute(request.customer_id)
        return PredictionResponse(
            customer_id=result.customer_id,
            churn_probability=result.churn_probability,
            prediction=result.prediction,
            model_version=result.model_version,
        )

    except FeatureNotFoundError as e:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Customer not found: {e}",
        )

    except ModelNotLoadedError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model not available: {e}",
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {e}",
        )

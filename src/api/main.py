"""
FastAPI application entry point.

This is the main module for the churn prediction API.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .infrastructure.config.settings import settings
from .routes import prediction_router

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level.upper()),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    logger.info("Starting Churn Prediction API")
    logger.info(f"MLflow tracking URI: {settings.mlflow_tracking_uri}")
    logger.info(f"Feast repo path: {settings.feast_repo_path}")
    yield
    logger.info("Shutting down Churn Prediction API")


# Create FastAPI application
app = FastAPI(
    title="Churn Prediction API",
    description="""
    A machine learning API for predicting customer churn.

    ## Features

    * **Real-time predictions**: Fetch features from Feast and predict churn
    * **Model versioning**: Uses MLflow Model Registry for model management
    * **Monitoring ready**: Logs predictions for drift detection with Evidently AI

    ## Architecture

    This API follows Hexagonal Architecture (Ports & Adapters) for clean separation
    between business logic and infrastructure concerns.
    """,
    version="1.0.0",
    lifespan=lifespan,
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(prediction_router)


@app.get("/health", tags=["health"])
def health_check() -> dict:
    """
    Health check endpoint.

    Returns the service status and configuration.
    """
    return {
        "status": "healthy",
        "service": "churn-prediction-api",
        "version": "1.0.0",
        "config": {
            "mlflow_tracking_uri": settings.mlflow_tracking_uri,
            "model_name": settings.model_name,
            "model_stage": settings.model_stage,
        },
    }


@app.get("/", tags=["root"])
def root() -> dict:
    """Root endpoint with API information."""
    return {
        "message": "Churn Prediction API",
        "docs": "/docs",
        "health": "/health",
    }

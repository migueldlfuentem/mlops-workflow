.PHONY: setup train serve monitor stop logs feast-apply feast-materialize clean help evidently-ui simulate-predictions

# Default target
help:
	@echo "MLOps Workflow - Available Commands:"
	@echo ""
	@echo "  make setup         - Start MLflow and apply Feast features"
	@echo "  make train         - Train the model and register in MLflow"
	@echo "  make promote       - Promote latest model to Production"
	@echo "  make serve         - Start the prediction API"
	@echo "  make evidently-ui  - Start the Evidently monitoring dashboard"
	@echo "  make monitor              - Run drift detection report"
	@echo "  make simulate-predictions - Generate sample predictions for drift testing"
	@echo "  make stop          - Stop all services"
	@echo "  make logs          - View container logs"
	@echo "  make clean         - Remove all containers and volumes"
	@echo ""
	@echo "  make feast-apply       - Apply Feast feature definitions"
	@echo "  make feast-materialize - Materialize features to online store"
	@echo ""
	@echo "UI Endpoints:"
	@echo "  MLflow:      http://localhost:5000"
	@echo "  API Docs:    http://localhost:8000/docs"
	@echo "  Evidently:   http://localhost:8080"
	@echo ""

# Setup: Start MLflow and apply Feast features
setup:
	@echo "Starting MLflow server..."
	docker-compose up -d mlflow
	@echo "Waiting for MLflow to be ready..."
	sleep 5
	@echo "Applying Feast features..."
	export PYTHONWARNINGS="ignore::UserWarning:feast.infra.online_stores.sqlite" && cd feature_repo && feast apply
	@echo "Setup complete! MLflow UI available at http://localhost:5000"

# Train the model
train:
	@echo "Training model..."
	docker-compose run --rm trainer
	@echo "Training complete! Check MLflow UI for results."

# Promote latest model to Production
promote:
	@echo "Promoting latest model to Production..."
	docker-compose run --rm trainer python -m src.training.promote
	@echo "Promotion complete!"

# Serve the prediction API
serve:
	@echo "Starting prediction API..."
	docker-compose up -d api
	@echo "API available at http://localhost:8000"
	@echo "Swagger docs at http://localhost:8000/docs"

# Start Evidently UI
evidently-ui:
	@echo "Starting Evidently UI..."
	docker-compose up -d evidently-ui
	@echo "Evidently UI available at http://localhost:8080"

# Run monitoring/drift detection
monitor:
	@echo "Running drift detection..."
	docker-compose run --rm monitor
	@echo "Reports saved to ./reports/"
	@echo "View results in Evidently UI at http://localhost:8080"

# Simulate predictions for drift testing
simulate-predictions:
	@echo "Simulating predictions..."
	python scripts/simulate_predictions.py --count 150
	@echo "Done! Now run 'make monitor' to check for drift."

# Start all services (MLflow, API, Evidently UI)
up:
	@echo "Starting all services..."
	docker-compose up -d mlflow api evidently-ui
	@echo ""
	@echo "Services running:"
	@echo "  MLflow:      http://localhost:5000"
	@echo "  API Docs:    http://localhost:8000/docs"
	@echo "  Evidently:   http://localhost:8080"

# Stop all services
stop:
	@echo "Stopping all services..."
	docker-compose down

# View logs
logs:
	docker-compose logs -f

# Clean up everything
clean:
	@echo "Removing containers and volumes..."
	docker-compose down -v --remove-orphans
	rm -rf reports/*.html reports/*.json
	@echo "Cleanup complete!"

# Feast commands
feast-apply:
	cd feature_repo && feast apply

feast-materialize:
	cd feature_repo && feast materialize-incremental $$(date +%Y-%m-%dT%H:%M:%S)

# Development commands
dev-install:
	pip install -r requirements.txt

dev-api:
	MLFLOW_TRACKING_URI=http://localhost:5000 \
	FEAST_REPO_PATH=./feature_repo \
	PREDICTIONS_PATH=./data/predictions \
	uvicorn src.api.main:app --reload --port 8000

# Generate sample data
generate-data:
	python feature_repo/data/generate_data.py

# Build Docker images
build:
	docker-compose build
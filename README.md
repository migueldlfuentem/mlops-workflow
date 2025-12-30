# MLOps Workflow

A demonstration MLOps application showcasing an end-to-end machine learning workflow for **Customer Churn Prediction** using open-source technologies.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Docker Compose                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐         │
│  │   MLflow    │    │   FastAPI   │    │   Trainer   │         │
│  │   Server    │◄───│     API     │    │  Container  │         │
│  │  :5000      │    │   :8000     │    │  (on-demand)│         │
│  └──────▲──────┘    └──────┬──────┘    └──────┬──────┘         │
│         │                  │                  │                 │
│         │           ┌──────▼──────┐           │                 │
│         │           │    Feast    │◄──────────┘                 │
│         │           │Feature Store│                             │
│         │           └─────────────┘                             │
│         │                                                       │
│  ┌──────┴──────┐    ┌─────────────┐                            │
│  │   Model     │    │  Evidently  │                            │
│  │  Registry   │    │  Monitoring │                            │
│  └─────────────┘    └─────────────┘                            │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## 🛠️ Technology Stack

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Feature Store** | Feast | Feature management and serving |
| **Experiment Tracking** | MLflow | Model versioning and registry |
| **Monitoring** | Evidently AI | Data drift detection |
| **API Framework** | FastAPI | Model serving |
| **ML Framework** | scikit-learn | Model training |
| **Orchestration** | Docker Compose | Container management |

## 📁 Project Structure

```
mlops-workflow/
├── src/
│   ├── api/                    # Inference API
│   │   ├── domain/             # Entities & Ports
│   │   ├── application/        # Use Cases
│   │   ├── infrastructure/     # Adapters (MLflow, Feast)
│   │   ├── routes/             # API endpoints
│   │   └── main.py
│   │
│   ├── training/               # Training scripts
│   │   ├── train.py            # Main training pipeline
│   │   ├── preprocess.py       # Data preprocessing
│   │   └── evaluate.py         # Model evaluation
│   │
│   └── monitoring/             # Monitoring scripts
│       └── drift_report.py     # Evidently drift detection
│
├── feature_repo/               # Feast feature definitions
│   ├── feature_store.yaml
│   ├── features.py
│   └── data/
│       └── customers.parquet
│
├── docker-compose.yaml
├── Dockerfile
├── requirements.txt
└── makefile
```

## 🚀 Quick Start

### Prerequisites

- Docker and Docker Compose
- Python 3.10+ (for local development)
- Make

### 1. Setup

Start MLflow and configure Feast:

```bash
make setup
```

This will:
- Start the MLflow tracking server
- Apply Feast feature definitions
- Make the feature store ready for use

### 2. Generate Data (Optional)

Generate synthetic customer data for the feature store:

```bash
make generate-data
```

### 3. Materialize Features

Load features into the online store (SQLite) for low-latency serving:

```bash
make feast-materialize
```

> **Note**: This step is critical for the Prediction API (`make serve`) to work, as it populates the online database.

### 4. Train the Model

Train a churn prediction model and register it in MLflow:

```bash
make train
```

After training:
- Check the MLflow UI at http://localhost:5000
- The model will be registered as `churn_classifier`

### 5. Promote to Production

Promote the latest trained model to the "Production" stage:

```bash
make promote
```

> **Note**: The Prediction API will only load models that are in the "Production" stage.

### 6. Serve Predictions


Start the prediction API:

```bash
make serve
```

The API will be available at:
- **Swagger UI**: http://localhost:8000/docs
- **Health Check**: http://localhost:8000/health

### 7. Make Predictions

```bash
curl -X POST "http://localhost:8000/api/v1/predict" \
  -H "Content-Type: application/json" \
  -d '{"customer_id": "CUST00001"}'
```

### 8. Monitor for Drift

After collecting predictions, run drift detection:

```bash
make monitor
```

Reports will be saved to `./reports/`.

### 9. Start Evidently UI

View the drift reports in a dashboard:

```bash
make evidently-ui
```

Access the dashboard at: http://localhost:8080

### 10. Stop Services

```bash
make stop
```

## 📖 Detailed Usage

### Make Commands

| Command | Description |
|---------|-------------|
| `make setup` | Start MLflow and apply Feast features |
| `make train` | Train the model |
| `make serve` | Start the prediction API |
| `make monitor` | Run drift detection |
| `make stop` | Stop all services |
| `make logs` | View container logs |
| `make clean` | Remove containers and volumes |
| `make help` | Show all available commands |

### Local Development

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the API locally:

```bash
make dev-api
```

### Feature Store

Apply feature definitions:

```bash
cd feature_repo && feast apply
```

Materialize features to online store:

```bash
make feast-materialize
```

View Feast UI:

```bash
cd feature_repo && feast ui
```

## 🔧 Configuration

Configuration is managed through environment variables. See `.env.example` for available options:

| Variable | Default | Description |
|----------|---------|-------------|
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow server URL |
| `MODEL_NAME` | `churn_classifier` | Registered model name |
| `MODEL_STAGE` | `Production` | Model stage to load |
| `FEAST_REPO_PATH` | `./feature_repo` | Feast repository path |
| `PREDICTIONS_PATH` | `./data/predictions` | Path to store predictions |

## 📊 Features

The churn prediction model uses the following features:

| Feature | Type | Description |
|---------|------|-------------|
| `tenure_months` | Int | Months as a customer |
| `monthly_charges` | Float | Monthly charge amount |
| `total_charges` | Float | Total charges to date |
| `contract_type` | Int | Contract type (encoded) |
| `payment_method` | Int | Payment method (encoded) |
| `num_support_tickets` | Int | Support tickets count |

## 🏛️ Architecture Details

### API Layer - Hexagonal Architecture

The API follows the Hexagonal Architecture (Ports & Adapters) pattern:

- **Domain**: Pure entities and port interfaces
- **Application**: Use cases that orchestrate business logic
- **Infrastructure**: Adapters for MLflow, Feast, and logging
- **Routes**: FastAPI endpoints

This enables:
- Easy testing through mock adapters
- Swappable infrastructure (e.g., change Feast to another feature store)
- Clear separation of concerns

### Training Pipeline

The training script follows MLOps best practices:
- Fetches features from Feast using `get_historical_features`
- Logs all parameters, metrics, and artifacts to MLflow
- Registers the model with a signature for validation
- Saves training baseline for drift detection

### Monitoring

Evidently AI monitors for:
- **Data Drift**: Changes in feature distributions
- **Alert Thresholds**: p-value < 0.05 on >30% of features

## 📝 License

This project is licensed under the GNU General Public License v3.0 - see the [LICENSE](LICENSE) file for details.

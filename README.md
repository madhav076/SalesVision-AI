# SalesVision AI - Enterprise Machine Learning & MLOps Platform

![Python Version](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)
![FastAPI](https://img.shields.io/badge/FastAPI-v0.100+-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-v1.25+-FF4B4B)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-v1.2+-F7931E)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)
![Kubernetes](https://img.shields.io/badge/Kubernetes-Supported-326CE5)

An enterprise-grade, end-to-end Machine Learning, Data Preprocessing, Automated EDA, REST Microservice, and Commercial Web Application platform for **Retail Sales Volume Forecasting**.

---

## 🌟 Key Architecture & Capabilities

- **Realistic Synthetic Dataset Generator**: Generates ~20,000 retail transaction records incorporating seasonality, weekend surges, holiday spikes, promotional discounts, store locations, and customer segments.
- **Production Data Validation**: Automated integrity checks for negative prices, invalid sales volumes, future transaction dates, duplicate transaction IDs, invalid enums, and missing ratio thresholds.
- **Zero Data-Leakage Preprocessor**: Scikit-Learn pipeline encapsulating median/mode imputation, IQR quantile outlier capping, One-Hot categorical encoding, and standard feature scaling.
- **12 Regression Algorithms**: Linear Regression, Ridge, Lasso, ElasticNet, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, AdaBoost, XGBoost, LightGBM, CatBoost.
- **Automated Hyperparameter Tuning**: Cross-validated `GridSearchCV` & `RandomizedSearchCV` with 5-fold CV.
- **Model Leaderboard & Best Model Selection**: Automatically ranks models by CV $R^2$ score and RMSE, serializing the winning estimator to `saved_models/best_model.pkl`.
- **Automated EDA Engine**: Exports 14 high-resolution (300 DPI) visual plots and 6 statistical summary tables/reports.
- **Commercial Streamlit Web Dashboard**: Responsive dark glassmorphism dashboard UI with 8 interactive pages, Plotly charts, manual & batch CSV predictions, prediction history logging, report browser, and settings.
- **FastAPI Production Microservice**: High-performance REST API with Pydantic v2 input validation, CORS middleware, latency tracking, and endpoints (`/health`, `/predict`, `/predict-batch`, `/upload-csv`, `/model-info`, `/metrics`, `/version`).
- **MLOps Monitoring & Data Drift Engine**: Kolmogorov-Smirnov (KS-test) and Wasserstein distance feature drift detector.
- **Production Infrastructure**: Multi-stage Dockerfiles, `docker-compose.yml`, Nginx reverse proxy config, Kubernetes deployment manifests (with HPA autoscaling), GitHub Actions CI/CD workflows, Makefile, and pyproject.toml.

---

## 📁 Enterprise Project Structure

```
sales_prediction/
│
├── api/                             # FastAPI REST Microservice
│   ├── app.py                       # FastAPI application factory
│   ├── routes.py                    # API endpoints (/health, /predict, /upload-csv, etc.)
│   ├── schemas.py                   # Pydantic v2 validation models
│   ├── middleware.py                # Process timer & security headers
│   └── utils.py                     # API response formatters
├── app/                             # Streamlit Commercial Web Dashboard
│   ├── Home.py                       # Main multi-page entry point & Landing Page
│   ├── assets/                      # Custom Glassmorphism CSS & branding
│   ├── components/                  # Reusable UI components (sidebar, cards, charts, tables, uploader)
│   ├── pages/                       # 8 Interactive Streamlit App Pages
│   └── utils/                       # Session state & data helpers
├── configs/
│   └── config.yaml                  # Centralized YAML configuration
├── data/
│   ├── raw/                         # Uncleaned input dataset (~20k rows)
│   ├── interim/                     # Cleaned & validated interim dataset
│   ├── processed/                   # Transformed ML splits (X_train, X_test, y_train, y_test)
│   └── sample/                      # Sample dataset for fast testing
├── deployment/                      # Production Deployment Manifests
│   ├── docker/                      # Dockerfile & Dockerfile.app
│   ├── docker-compose.yml           # Multi-container orchestrator (API + App + Nginx)
│   ├── nginx/                       # Nginx reverse proxy configuration
│   ├── kubernetes/                  # Kubernetes Deployment, Service, ConfigMap, HPA, Ingress
│   └── scripts/                     # Bash execution & deployment scripts
├── docs/                            # Comprehensive Technical Documentation
│   ├── api_docs.md                  # REST API Specification & cURL examples
│   ├── deployment_guide.md          # Local, Docker & Kubernetes deployment guide
│   ├── docker_guide.md              # Containerization specs
│   ├── kubernetes_guide.md          # Cluster scaling specs
│   ├── mlops_monitoring.md          # Data drift and health alert guide
│   └── architecture.md              # System design and component interactions
├── logs/                            # Centralized log outputs
├── monitoring/                      # MLOps Monitoring & Data Drift Engine
│   ├── drift_detection.py           # Kolmogorov-Smirnov & Wasserstein drift monitor
│   ├── monitor.py                   # System resource usage (CPU, Memory, Latency)
│   └── alerts.py                    # Drift warning triggers
├── outputs/
│   ├── figures/                     # 22 High-DPI plot images (.png)
│   ├── reports/                     # Statistical CSV tables & JSON/Markdown reports
│   ├── predictions/                 # Prediction output exports
│   └── experiments/                 # Structured JSON experiment tracking manifests
├── saved_models/                    # Serialized preprocessing artifacts & winning model
├── src/                             # Core Data Engineering & ML Package
│   ├── data/                        # Ingestion, generation & validation modules
│   ├── features/                    # Imputation, outlier handling, encoding, scaling modules
│   ├── models/                      # Trainer, evaluator, predictor, explainability, metrics modules
│   ├── pipeline/                    # Pipeline orchestrators (data & preprocessing)
│   ├── visualization/               # Plotting functions & automated EDA engine
│   └── utils/                       # Config loader, constants, IO & logging utilities
├── tests/                           # Pytest Unit & Integration Testing Suite
├── .env.example                     # Environment variables template
├── .github/workflows/               # GitHub Actions CI & CD automation
├── LICENSE                          # Open-source MIT License
├── Makefile                         # Unified CLI task automation
├── pyproject.toml                   # Modern Python build & tool config
├── README.md                        # Documentation
├── requirements.txt                 # Dependencies
├── setup.py                         # Package installation script
└── train.py                         # Master orchestration script
```

---

## ⚡ Quick Start Guide

### 1. Installation
```bash
# Install dependencies
pip install -r requirements.txt

# Or install package in editable mode
pip install -e .
```

### 2. Execute End-to-End ML Pipeline
Executes data generation, validation, preprocessing, EDA, model training, tuning, evaluation, leaderboard ranking, and best model serialization:
```bash
python train.py
# Or using Makefile:
make train
```

### 3. Launch Streamlit Web Dashboard
```bash
streamlit run app/Home.py
# Or using Makefile:
make run-app
```
Access the interactive dashboard at `http://localhost:8501`.

### 4. Launch FastAPI REST Microservice
```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
# Or using Makefile:
make run-api
```
Access interactive Swagger API docs at `http://localhost:8000/docs`.

---

## 🚀 Docker & Microservice Deployment

### Run with Docker Compose
```bash
docker-compose -f deployment/docker-compose.yml up --build -d
```
- **FastAPI API**: `http://localhost:8000/docs`
- **Streamlit UI**: `http://localhost:8501`
- **Nginx Reverse Proxy**: `http://localhost:80`

---

## 📡 API Example Usage

### Single Prediction (`POST /predict`)
```bash
curl -X 'POST' \
  'http://localhost:8000/predict' \
  -H 'Content-Type: application/json' \
  -d '{
  "Transaction_ID": "TXN_100001",
  "Date": "2023-06-15",
  "Store_ID": "STR_101",
  "Store_Location": "Urban",
  "Product_Category": "Electronics",
  "Customer_Segment": "VIP",
  "Unit_Price": 250.0,
  "Discount_Pct": 0.15,
  "Is_Promotion": 1,
  "Is_Holiday": 0
}'
```

---

## 🧪 Testing Suite
```bash
python -m pytest tests/ -v
```

---

## 📄 License
Distributed under the MIT License. See [LICENSE](file:///c:/Users/udayg/Desktop/sale%20prediction%20model/sales_prediction/LICENSE) for more information.

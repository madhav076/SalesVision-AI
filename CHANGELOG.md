# Changelog

All notable changes to the **SalesVision AI** platform are documented in this file. The project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.0.0] - 2026-07-22

### Added
- **FastAPI REST Microservice (`api/`)**: High-performance REST endpoints (`/health`, `/predict`, `/predict-batch`, `/upload-csv`, `/model-info`, `/metrics`, `/version`) with Pydantic v2 data validation schemas and CORS security middleware.
- **Commercial Streamlit Web Dashboard (`app/`)**: Responsive dark glassmorphism UI featuring 8 interactive pages (`Dashboard`, `Sales Prediction`, `Data Explorer`, `Model Performance`, `Prediction History`, `Reports`, `Settings`, `About`).
- **MLOps Monitoring Engine (`monitoring/`)**: Feature data drift detection using Kolmogorov-Smirnov (KS-test) and Wasserstein distance, system CPU/memory resource monitor, and alert triggers.
- **Production Infrastructure (`deployment/`)**: Multi-stage Docker containers (`Dockerfile`, `Dockerfile.app`), `docker-compose.yml`, Nginx reverse proxy configuration, Kubernetes deployment manifests (`Deployment`, `Service`, `ConfigMap`, `Secret`, `Ingress`, `HPA`), and local automation scripts.
- **CI/CD Workflows (`.github/workflows/`)**: Automated GitHub Actions pipelines for linting, unit testing, import verification, and Docker image builds.
- **Governance Suite**: `CHANGELOG.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `Makefile`, `pyproject.toml`, `setup.py`, and `LICENSE`.

### Changed
- Centralized all system configurations in `configs/config.yaml` and column names in `src/utils/constants.py`.
- Improved Master Preprocessor artifact serialization (`scaler.pkl`, `encoder.pkl`, `preprocessing_pipeline.pkl`, `feature_names.json`).

---

## [1.5.0] - 2026-07-22

### Added
- **12 Regression Models**: Linear Regression, Ridge, Lasso, ElasticNet, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, AdaBoost, XGBoost, LightGBM, CatBoost.
- **Automated Hyperparameter Tuning**: Cross-validated `GridSearchCV` & `RandomizedSearchCV` with 5-fold CV.
- **Model Leaderboard & Selection**: Automated ranking by CV $R^2$ score and RMSE.
- **Explainability**: Feature importance plots, permutation importance, PDP, and optional SHAP analysis.

---

## [1.0.0] - 2026-07-22

### Added
- Initial release of Sales Prediction project setup and folder structure.
- Synthetic retail dataset generator (~20,000 records).
- Automated Data Validation Engine (`src/data/validator.py`).
- Automated EDA Engine (`src/visualization/eda.py`) exporting 14 high-resolution plots and statistical summary tables.

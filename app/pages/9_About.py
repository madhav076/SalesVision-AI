"""
About & System Architecture Page for SalesVision AI.
Provides technical documentation, system architecture breakdown, technology stack details, and MLOps roadmap.
"""

import os
import sys
import streamlit as st

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.utils.state import init_session_state
from app.utils.helpers import load_css
from app.components.navbar import render_navbar
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="About - SalesVision AI", page_icon="ℹ️", layout="wide")
load_css()
init_session_state()
render_sidebar()
render_navbar(active_page="About")

st.title("ℹ️ About SalesVision AI Platform")
st.markdown("Enterprise-grade Sales Forecasting & Machine Learning Intelligence System.")

st.markdown(
    """
    ### 📌 Platform Overview
    **SalesVision AI** is an enterprise AI SaaS platform engineered for retail sales forecasting and automated decision intelligence.
    It combines synthetic transaction generation (~20,000 records), data schema validation, zero-leakage scikit-learn feature preprocessing, automated EDA profiling, hyperparameter tuning across 12 regression models, SHAP explainability diagnostics, and an interactive dark commercial SaaS UI.

    ---

    ### 🛠️ Commercial Technology Stack
    - **UI/UX Framework**: Streamlit, Custom Glassmorphism CSS, Plotly Express & Graph Objects
    - **Language & Core**: Python 3.13 / 3.12 / 3.10+
    - **Data Pipeline**: Pandas, NumPy
    - **Machine Learning**: Scikit-Learn (Linear, Ridge, Lasso, ElasticNet, DecisionTree, RandomForest, ExtraTrees, GradientBoosting, AdaBoost)
    - **Serialization & Config**: Joblib, JSON, YAML

    ---

    ### 🏗️ Architecture & Component Design
    ```
    sales_prediction/
    ├── app/                     # Multi-Page Streamlit Enterprise Commercial SaaS UI
    │   ├── assets/              # Enterprise Dark CSS Stylesheet (Inter Font, Design Tokens)
    │   ├── components/          # Navbar, Sidebar, KPI Cards, 18-Chart Plotly Suite, Tables
    │   ├── pages/               # Dashboard, Predictions, Analytics, Explorer, Leaderboard, History, Reports, Settings, About
    ├── configs/                 # Centralized YAML Configuration
    ├── data/                    # Raw, Interim, Processed, Sample CSV Data
    ├── outputs/                 # Figures, Reports, Experiments, Predictions
    ├── saved_models/            # Serialized Scaler, Encoder, Preprocessor & Best Model
    └── src/                     # Core ML Pipeline (data, features, models, visualization)
    ```

    ---

    ### 🚀 Future MLOps Roadmap
    1. **Containerization**: Dockerfile & Docker Compose cloud deployment.
    2. **REST API**: FastAPI inference microservice with OpenAPI / Swagger documentation.
    3. **Model Drift Monitoring**: Evidently AI integration for real-time drift detection.
    """
)

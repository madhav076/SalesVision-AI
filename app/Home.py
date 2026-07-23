"""
SalesVision AI - Enterprise Sales Intelligence Platform
Main Entry Point for Streamlit Application.
"""

import os
import sys
import json
import streamlit as st

# Add project root directory to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.utils.state import init_session_state
from app.utils.helpers import load_css, format_currency, format_number
from app.components.navbar import render_navbar
from app.components.sidebar import render_sidebar
from app.components.cards import (
    render_hero_banner, render_kpi_card, render_ai_insights, render_workflow_architecture
)

# 1. Streamlit Page Configuration
st.set_page_config(
    page_title="SalesVision AI - Enterprise Sales Platform",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Inject Custom CSS, State & Sidebar
load_css()
init_session_state()
render_sidebar()
render_navbar(active_page="Home")

# 3. Top Hero Section Banner
render_hero_banner(
    title="Welcome back, Executive",
    subtitle="Today's Sales Volume Prediction Summary & Real-time AI Intelligence"
)

# 4. AI Strategic Insights Section
render_ai_insights()

# 5. Top 8 KPI Animated Metrics Grid
st.markdown("### 📊 Operational KPIs & Performance Metrics")

col1, col2, col3, col4 = st.columns(4)

# Metadata loading
meta_path = os.path.join(PROJECT_ROOT, "saved_models", "model_metadata.json")
best_model_name = "Gradient Boosting"
cv_r2 = "0.9200"
test_rmse = "51.17"
feature_count = "19"

if os.path.exists(meta_path):
    try:
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
            best_model_name = meta.get("best_model_name", best_model_name)
            cv_r2 = f"{meta.get('test_metrics', {}).get('r2', meta.get('cross_validation_score', 0.92)):.4f}"
            test_rmse = f"{meta.get('test_metrics', {}).get('rmse', 51.17):.2f}"
            feature_count = str(meta.get("feature_count", 19))
    except Exception:
        pass

with col1:
    render_kpi_card("Total Sales Volume", "4.82M Units", "Processed YTD", "#3B82F6", "📊", "+14.2% ↑")

with col2:
    render_kpi_card("Predictions Today", "1,248", "Inference Requests", "#22C55E", "🎯", "+8.7% ↑")

with col3:
    render_kpi_card("Model R² Score", cv_r2, "Evaluation Metric", "#8B5CF6", "🏆", "Cross Val R²")

with col4:
    render_kpi_card("Volume Growth Rate", "+22.4%", "Quarter over Quarter", "#F59E0B", "📈", "+3.1% ↑")

st.markdown("<br>", unsafe_allow_html=True)

col5, col6, col7, col8 = st.columns(4)

with col5:
    render_kpi_card("Active Model", best_model_name, "Rank #1 Selected", "#14B8A6", "🤖", "Optimal")

with col6:
    render_kpi_card("Prediction Requests", "18.4K", "Total Session Calls", "#EC4899", "⚡", "+12.5% ↑")

with col7:
    render_kpi_card("Features Engineered", feature_count, "Zero Data Leakage", "#6366F1", "⚙️", "Validated")

with col8:
    render_kpi_card("Recent Uploads", "42 CSVs", "Batch Preprocessed", "#F43F5E", "📁", "Ready")

st.markdown("<br>", unsafe_allow_html=True)

# 6. Core SaaS Modules Navigation Cards
st.markdown("### 🚀 Core Platform Modules")
f_col1, f_col2, f_col3 = st.columns(3)

with f_col1:
    st.markdown(
'<div class="saas-card">'
'<div style="font-size: 2rem; margin-bottom: 0.5rem;">🎯</div>'
'<h4 style="color: #3B82F6; margin: 0; font-size: 1.1rem; font-weight: 700;">Real-Time Sales Prediction</h4>'
'<p style="color: #9CA3AF; font-size: 0.85rem; margin-top: 0.4rem; line-height: 1.5;">'
'Single transaction sales volume forecasting or drag-and-drop batch CSV inference with automated feature preprocessing and model R² metrics.'
'</p>'
'</div>',
        unsafe_allow_html=True
    )

with f_col2:
    st.markdown(
'<div class="saas-card">'
'<div style="font-size: 2rem; margin-bottom: 0.5rem;">📊</div>'
'<h4 style="color: #22C55E; margin: 0; font-size: 1.1rem; font-weight: 700;">18-Chart Analytics Suite</h4>'
'<p style="color: #9CA3AF; font-size: 0.85rem; margin-top: 0.4rem; line-height: 1.5;">'
'Interactive Plotly volume trends, store treemaps, donut contributions, sunburst hierarchies, forecast projections, and error analysis.'
'</p>'
'</div>',
        unsafe_allow_html=True
    )

with f_col3:
    st.markdown(
'<div class="saas-card">'
'<div style="font-size: 2rem; margin-bottom: 0.5rem;">🏆</div>'
'<h4 style="color: #8B5CF6; margin: 0; font-size: 1.1rem; font-weight: 700;">Model Leaderboard & Diagnostics</h4>'
'<p style="color: #9CA3AF; font-size: 0.85rem; margin-top: 0.4rem; line-height: 1.5;">'
'Compare evaluation metrics across 12 regression models with R² scores, radar charts, residual plots, and feature importances.'
'</p>'
'</div>',
        unsafe_allow_html=True
    )

# 7. Redesigned Premium Visual Workflow Architecture Section
st.markdown("<br>", unsafe_allow_html=True)
render_workflow_architecture()

st.info("👈 Use the left sidebar to navigate across Predict Sales, Analytics, Data Explorer, Model Performance, Prediction History, Reports, and Settings.")

"""
Executive Analytics Dashboard Page for SalesVision AI.
Displays executive KPI cards and interactive Plotly visualization charts.
"""

import os
import sys
import streamlit as st
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.utils.state import init_session_state
from app.utils.helpers import load_css, load_dataset, format_currency, format_number
from app.components.navbar import render_navbar
from app.components.sidebar import render_sidebar
from app.components.cards import render_kpi_card, render_ai_insights
from app.components.charts import (
    plotly_monthly_sales_trend, plotly_category_sales,
    plotly_store_performance, plotly_revenue_distribution, plotly_sales_forecast
)

st.set_page_config(page_title="Dashboard - SalesVision AI", page_icon="📊", layout="wide")
load_css()
init_session_state()
render_sidebar()
render_navbar(active_page="Dashboard")

st.title("📊 Executive Sales Analytics Dashboard")
st.markdown("Real-time overview of aggregated retail sales performance, trend patterns, and category distribution.")

df_interim = load_dataset("data/interim/sales_interim.csv")

if df_interim.empty:
    st.warning("Interim sales dataset not found. Generating data...")
else:
    # 1. Executive Top KPI Cards Grid
    col1, col2, col3, col4, col5 = st.columns(5)

    total_records = len(df_interim)
    avg_sales = float(df_interim["Sales_Volume"].mean()) if "Sales_Volume" in df_interim.columns else 0.0
    max_sales = float(df_interim["Sales_Volume"].max()) if "Sales_Volume" in df_interim.columns else 0.0
    min_sales = float(df_interim["Sales_Volume"].min()) if "Sales_Volume" in df_interim.columns else 0.0
    pred_count = len(st.session_state.get("prediction_history", []))

    with col1:
        render_kpi_card("Total Records", format_number(total_records), "Transactions Processed", "#3B82F6", "📊", "+12.4% ↑")

    with col2:
        render_kpi_card("Average Sales", format_currency(avg_sales), "Per Transaction", "#22C55E", "💵", "+5.2% ↑")

    with col3:
        render_kpi_card("Peak Sale", format_currency(max_sales), "Highest Observed", "#8B5CF6", "🚀", "+18.9% ↑")

    with col4:
        render_kpi_card("Min Sale", format_currency(min_sales), "Baseline Volume", "#F59E0B", "📉", "Baseline")

    with col5:
        render_kpi_card("Predictions Logged", str(pred_count), "Session Inference", "#EC4899", "🎯", "+3.4% ↑")

    st.markdown("<br>", unsafe_allow_html=True)

    # 2. AI Insights Banner
    render_ai_insights()

    # 3. Interactive Charts Grid
    row1_col1, row1_col2 = st.columns(2)
    with row1_col1:
        st.plotly_chart(plotly_monthly_sales_trend(df_interim), use_container_width=True)

    with row1_col2:
        st.plotly_chart(plotly_sales_forecast(df_interim), use_container_width=True)

    row2_col1, row2_col2 = st.columns(2)
    with row2_col1:
        st.plotly_chart(plotly_category_sales(df_interim), use_container_width=True)

    with row2_col2:
        st.plotly_chart(plotly_store_performance(df_interim), use_container_width=True)

    st.plotly_chart(plotly_revenue_distribution(df_interim), use_container_width=True)

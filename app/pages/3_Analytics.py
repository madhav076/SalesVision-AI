"""
18-Chart Analytics Suite Page for SalesVision AI.
Provides complete interactive Plotly analytics dashboard across sales volume, category, region, and model diagnostic charts.
"""

import os
import sys
import streamlit as st
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.utils.state import init_session_state
from app.utils.helpers import load_css, load_dataset
from app.components.navbar import render_navbar
from app.components.sidebar import render_sidebar
from app.components.charts import (
    plotly_monthly_sales_trend, plotly_category_sales, plotly_revenue_distribution,
    plotly_region_performance, plotly_store_performance, plotly_product_contribution,
    plotly_customer_segmentation, plotly_correlation_heatmap, plotly_feature_importance,
    plotly_actual_vs_predicted, plotly_residual_distribution, plotly_error_analysis,
    plotly_sales_forecast, plotly_weekly_performance, plotly_revenue_by_category_sunburst,
    plotly_top_products_race, plotly_model_comparison_radar, plotly_model_r2_gauge
)

st.set_page_config(page_title="Analytics - SalesVision AI", page_icon="📈", layout="wide")
load_css()
init_session_state()
render_sidebar()
render_navbar(active_page="Analytics")

st.title("📈 18-Chart Interactive Analytics Suite")
st.markdown("Comprehensive visual intelligence platform featuring real-time interactive Plotly charts, range selectors, and model diagnostic graphs.")

df_interim = load_dataset("data/interim/sales_interim.csv")

if df_interim.empty:
    st.warning("Interim dataset not available for visual analytics.")
else:
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Sales & Volume Trends",
        "🗺️ Category & Geographic Intelligence",
        "🎯 Customer & Feature Analytics",
        "🏆 Model Diagnostics & Forecasting"
    ])

    # TAB 1: Sales & Volume Trends
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plotly_monthly_sales_trend(df_interim), use_container_width=True)
        with col2:
            st.plotly_chart(plotly_sales_forecast(df_interim), use_container_width=True)

        st.plotly_chart(plotly_weekly_performance(df_interim), use_container_width=True)

    # TAB 2: Category & Geographic Intelligence
    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plotly_category_sales(df_interim), use_container_width=True)
        with col2:
            st.plotly_chart(plotly_region_performance(df_interim), use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            st.plotly_chart(plotly_product_contribution(df_interim), use_container_width=True)
        with col4:
            st.plotly_chart(plotly_top_products_race(df_interim), use_container_width=True)

        col5, col6 = st.columns(2)
        with col5:
            st.plotly_chart(plotly_store_performance(df_interim), use_container_width=True)
        with col6:
            st.plotly_chart(plotly_revenue_by_category_sunburst(df_interim), use_container_width=True)

    # TAB 3: Customer & Feature Analytics
    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plotly_customer_segmentation(df_interim), use_container_width=True)
        with col2:
            st.plotly_chart(plotly_feature_importance(), use_container_width=True)

        st.plotly_chart(plotly_correlation_heatmap(df_interim), use_container_width=True)

    # TAB 4: Model Diagnostics & Forecasting
    with tab4:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(plotly_revenue_distribution(df_interim), use_container_width=True)
        with col2:
            st.plotly_chart(plotly_actual_vs_predicted(), use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            st.plotly_chart(plotly_residual_distribution(), use_container_width=True)
        with col4:
            st.plotly_chart(plotly_error_analysis(df_interim), use_container_width=True)

        col5, col6 = st.columns(2)
        with col5:
            st.plotly_chart(plotly_model_comparison_radar(), use_container_width=True)
        with col6:
            st.plotly_chart(plotly_model_r2_gauge(), use_container_width=True)

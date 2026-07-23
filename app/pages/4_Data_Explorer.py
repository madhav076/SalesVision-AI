"""
Interactive Data Explorer Page for SalesVision AI.
Provides interactive data filtering, dynamic Plotly exploration plots, and statistics summary.
"""

import os
import sys
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.utils.state import init_session_state
from app.utils.helpers import load_css, load_dataset
from app.components.navbar import render_navbar
from app.components.sidebar import render_sidebar
from app.components.charts import plotly_correlation_heatmap

st.set_page_config(page_title="Data Explorer - SalesVision AI", page_icon="🔍", layout="wide")
load_css()
init_session_state()
render_sidebar()
render_navbar(active_page="Data Explorer")

st.title("🔍 Interactive Exploratory Data Analysis")
st.markdown("Filter, inspect, and visualize raw and interim retail sales datasets.")

df = load_dataset("data/interim/sales_interim.csv")

if df.empty:
    st.warning("Interim dataset not available.")
else:
    # Sidebar Filters
    st.sidebar.markdown("### 🎛️ Data Filtering Controls")
    
    categories = df["Product_Category"].dropna().unique().tolist() if "Product_Category" in df.columns else []
    selected_cats = st.sidebar.multiselect("Select Product Categories", categories, default=categories)

    locations = df["Store_Location"].dropna().unique().tolist() if "Store_Location" in df.columns else []
    selected_locs = st.sidebar.multiselect("Select Store Locations", locations, default=locations)

    if "Unit_Price" in df.columns:
        min_p = float(df["Unit_Price"].min())
        max_p = float(df["Unit_Price"].max())
        price_range = st.sidebar.slider("Unit Price Range ($)", min_p, max_p, (min_p, max_p))
    else:
        price_range = (0.0, 1000.0)

    # Filter Application
    filtered_df = df.copy()
    if selected_cats and "Product_Category" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["Product_Category"].isin(selected_cats)]
    if selected_locs and "Store_Location" in filtered_df.columns:
        filtered_df = filtered_df[filtered_df["Store_Location"].isin(selected_locs)]
    if "Unit_Price" in filtered_df.columns:
        filtered_df = filtered_df[
            (filtered_df["Unit_Price"] >= price_range[0]) & (filtered_df["Unit_Price"] <= price_range[1])
        ]

    st.markdown(f"**Filtered Dataset View**: `{len(filtered_df):,}` records matched filters (out of `{len(df):,}` total).")

    # Tabs View
    tab1, tab2, tab3 = st.tabs(["📋 Data Table & Stats", "📈 Distribution Plots", "🔥 Correlation & Relationships"])

    with tab1:
        st.dataframe(filtered_df.head(500), use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Numerical Feature Statistics")
            st.dataframe(filtered_df.describe().T, use_container_width=True)

        with col2:
            st.markdown("#### Missing Values Breakdown")
            missing_df = pd.DataFrame({
                "Column": filtered_df.columns,
                "Missing Count": filtered_df.isnull().sum().values,
                "Missing Pct (%)": (filtered_df.isnull().sum().values / max(1, len(filtered_df))) * 100
            })
            st.dataframe(missing_df, use_container_width=True)

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            if "Sales_Volume" in filtered_df.columns:
                fig_hist = px.histogram(
                    filtered_df, x="Sales_Volume", nbins=40, title="Sales Volume Histogram",
                    template="plotly_dark", color_discrete_sequence=["#3B82F6"]
                )
                fig_hist.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,0.5)")
                st.plotly_chart(fig_hist, use_container_width=True)

        with col2:
            if "Unit_Price" in filtered_df.columns:
                fig_box = px.box(
                    filtered_df, x="Product_Category", y="Unit_Price", color="Product_Category",
                    title="Unit Price Boxplot per Category", template="plotly_dark"
                )
                fig_box.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,0.5)")
                st.plotly_chart(fig_box, use_container_width=True)

    with tab3:
        st.plotly_chart(plotly_correlation_heatmap(filtered_df), use_container_width=True)

        if "Unit_Price" in filtered_df.columns and "Sales_Volume" in filtered_df.columns:
            fig_scatter = px.scatter(
                filtered_df.sample(min(1000, len(filtered_df))),
                x="Unit_Price", y="Sales_Volume", color="Product_Category",
                title="Price vs Sales Volume Scatter Plot", template="plotly_dark", opacity=0.7
            )
            fig_scatter.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,0.5)")
            st.plotly_chart(fig_scatter, use_container_width=True)

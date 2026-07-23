"""
Helper utilities for Streamlit dashboard app.
Provides custom CSS injectors, Plotly chart formatting, cached data loading, and CSV export helpers.
"""

import os
import streamlit as st
import pandas as pd
from typing import Optional

def load_css(css_path: str = "app/assets/styles.css") -> None:
    """Injects custom CSS styling into Streamlit app."""
    if not os.path.exists(css_path):
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        alt_path = os.path.join(base_dir, "assets", "styles.css")
        if os.path.exists(alt_path):
            css_path = alt_path
        else:
            return

    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

@st.cache_data(ttl=600)
def load_dataset(file_path: str) -> pd.DataFrame:
    """Cached loader for raw or interim CSV dataset."""
    if not os.path.exists(file_path):
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        alt_path = os.path.join(base_dir, file_path)
        if os.path.exists(alt_path):
            file_path = alt_path
        else:
            return pd.DataFrame()

    df = pd.read_csv(file_path)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    return df

def format_currency(value: float) -> str:
    """Formats float value as currency/sales volume string."""
    if value >= 1e6:
        return f"${value/1e6:.2f}M"
    elif value >= 1e3:
        return f"${value/1e3:.1f}K"
    else:
        return f"${value:,.2f}"

def format_number(value: float) -> str:
    """Formats float or int with commas."""
    return f"{value:,.0f}" if value.is_integer() else f"{value:,.2f}"

"""
CSV Uploader Component Module for SalesVision AI.
Provides drag-and-drop file uploader card for batch CSV inference.
"""

import streamlit as st
import pandas as pd
from typing import Optional

def render_csv_uploader() -> Optional[pd.DataFrame]:
    """Renders customized drag & drop CSV file uploader card."""
    st.markdown(
'<div class="saas-card" style="border: 2px dashed rgba(59, 130, 246, 0.4); text-align: center; padding: 1.5rem;">'
'<div style="font-size: 2.2rem; margin-bottom: 0.5rem;">📁</div>'
'<h4 style="color: #FFFFFF; margin: 0; font-size: 1.1rem; font-weight: 700;">Drag & Drop Batch CSV File</h4>'
'<p style="color: #9CA3AF; font-size: 0.85rem; margin-top: 0.25rem;">Support for CSV transaction files up to 50MB with multi-row features.</p>'
'</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Choose a CSV file",
        type=["csv"],
        help="Upload CSV dataset matching the required input schema.",
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        try:
            df = pd.read_csv(uploaded_file)
            st.success(f"Successfully loaded file `{uploaded_file.name}` with `{len(df):,}` rows and `{len(df.columns)}` columns.")
            return df
        except Exception as e:
            st.error(f"Failed to read CSV file: {str(e)}")
            return None

    return None

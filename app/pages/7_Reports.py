"""
Report Management & Browser Page for SalesVision AI.
Allows viewing and downloading generated Markdown reports, JSON metrics, and CSV summary tables.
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

st.set_page_config(page_title="Reports - SalesVision AI", page_icon="📄", layout="wide")
load_css()
init_session_state()
render_sidebar()
render_navbar(active_page="Reports")

st.title("📄 System Reports & Analytical Documents")
st.markdown("Browse, preview, and export generated EDA, Model Validation, and Audit reports.")

reports_dir = os.path.join(PROJECT_ROOT, "outputs", "reports")

tab1, tab2, tab3 = st.tabs(["📊 EDA Report", "🏆 Training Report", "📋 Model Leaderboard MD"])

with tab1:
    eda_path = os.path.join(reports_dir, "eda_report.md")
    if os.path.exists(eda_path):
        with open(eda_path, "r", encoding="utf-8") as f:
            content = f.read()
        st.markdown(content)
        st.download_button("📥 Download EDA Report (.md)", content, file_name="eda_report.md", mime="text/markdown", use_container_width=True)
    else:
        st.info("EDA report not generated yet.")

with tab2:
    train_path = os.path.join(reports_dir, "training_report.md")
    if os.path.exists(train_path):
        with open(train_path, "r", encoding="utf-8") as f:
            content = f.read()
        st.markdown(content)
        st.download_button("📥 Download Training Report (.md)", content, file_name="training_report.md", mime="text/markdown", use_container_width=True)
    else:
        st.info("Training report not generated yet.")

with tab3:
    comp_path = os.path.join(reports_dir, "model_comparison.md")
    if os.path.exists(comp_path):
        with open(comp_path, "r", encoding="utf-8") as f:
            content = f.read()
        st.markdown(content)
        st.download_button("📥 Download Leaderboard (.md)", content, file_name="model_comparison.md", mime="text/markdown", use_container_width=True)
    else:
        st.info("Model comparison markdown not generated yet.")

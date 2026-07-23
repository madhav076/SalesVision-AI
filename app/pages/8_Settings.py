"""
Settings & System Administration Page for SalesVision AI.
Allows cache clearing, model artifact reloading, theme configuration, and system inspection.
"""

import os
import sys
import streamlit as st
import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.utils.state import init_session_state, clear_prediction_history
from app.utils.helpers import load_css
from app.components.navbar import render_navbar
from app.components.sidebar import render_sidebar
from src.models.predictor import SalesPredictor

st.set_page_config(page_title="Settings - SalesVision AI", page_icon="⚙️", layout="wide")
load_css()
init_session_state()
render_sidebar()
render_navbar(active_page="Settings")

st.title("⚙️ System Settings & Administration")
st.markdown("Configure system preferences, manage caches, reload model artifacts, and inspect active config parameters.")

col1, col2 = st.columns(2)

with col1:
    st.markdown("### 🛠️ Administrative Controls")
    
    if st.button("🔄 Clear App Cache & Reload ML Models", use_container_width=True):
        st.cache_data.clear()
        st.cache_resource.clear()
        try:
            saved_dir = st.session_state["config"]["paths"]["saved_models_dir"]
            st.session_state["predictor"] = SalesPredictor(saved_models_dir=saved_dir)
            st.success("Successfully cleared cache and reloaded ML prediction model!")
        except Exception as e:
            st.error(f"Failed to reload model: {str(e)}")

    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🗑️ Reset Session Prediction History", use_container_width=True):
        clear_prediction_history()
        st.success("Prediction history cleared!")

with col2:
    st.markdown("### 📄 Active Configuration (`config.yaml`)")
    config = st.session_state.get("config", {})
    st.code(yaml.dump(config, default_flow_style=False), language="yaml")

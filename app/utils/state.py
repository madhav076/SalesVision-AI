"""
Session State Manager for Streamlit Sales Prediction App.
Initializes persistent states across page navigation, including prediction logs,
loaded models, preprocessors, and user preferences.
"""

import os
import streamlit as st
import pandas as pd
import datetime
from typing import Dict, Any, Optional

from src.utils.config import load_config
from src.models.predictor import SalesPredictor

def init_session_state() -> None:
    """
    Initializes global Streamlit session state variables if not present.
    """
    # 1. Load System Configuration
    if "config" not in st.session_state:
        try:
            st.session_state["config"] = load_config("configs/config.yaml")
        except Exception:
            base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
            st.session_state["config"] = load_config(os.path.join(base_dir, "configs", "config.yaml"))

    # 2. Initialize Prediction History Log
    if "prediction_history" not in st.session_state:
        st.session_state["prediction_history"] = []

    # 3. Theme & UI preferences
    if "theme" not in st.session_state:
        st.session_state["theme"] = "Dark"

    # 4. Predictor Instance
    if "predictor" not in st.session_state:
        try:
            saved_models_dir = st.session_state["config"]["paths"]["saved_models_dir"]
            st.session_state["predictor"] = SalesPredictor(saved_models_dir=saved_models_dir)
            st.session_state["predictor_loaded"] = True
        except Exception as e:
            st.session_state["predictor"] = None
            st.session_state["predictor_loaded"] = False
            st.session_state["predictor_error"] = str(e)

def add_to_prediction_history(
    input_data: Dict[str, Any],
    predicted_sales: float,
    prediction_type: str = "Single"
) -> None:
    """
    Adds a prediction record to session state history.
    """
    record = {
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "prediction_type": prediction_type,
        "predicted_sales": round(predicted_sales, 2),
        **input_data
    }
    st.session_state["prediction_history"].append(record)

def get_prediction_history_df() -> pd.DataFrame:
    """
    Returns prediction history as a pandas DataFrame.
    """
    history = st.session_state.get("prediction_history", [])
    if not history:
        return pd.DataFrame(columns=["timestamp", "prediction_type", "predicted_sales"])
    return pd.DataFrame(history)

def clear_prediction_history() -> None:
    """
    Resets prediction history.
    """
    st.session_state["prediction_history"] = []

"""
Prediction History Page for SalesVision AI.
Logs, filters, searches, and exports prediction queries performed during the session.
"""

import os
import sys
import streamlit as st
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.utils.state import init_session_state, get_prediction_history_df, clear_prediction_history
from app.utils.helpers import load_css
from app.components.navbar import render_navbar
from app.components.sidebar import render_sidebar

st.set_page_config(page_title="Prediction History - SalesVision AI", page_icon="📜", layout="wide")
load_css()
init_session_state()
render_sidebar()
render_navbar(active_page="Prediction History")

st.title("📜 Session Prediction History & Query Logs")
st.markdown("Inspect, search, filter, and export all sales prediction queries performed during the session.")

df_hist = get_prediction_history_df()

if df_hist.empty:
    st.info("No predictions recorded yet in the current session. Go to the **Predict Sales** page to generate predictions!")
else:
    col1, col2 = st.columns([3, 1])
    with col1:
        search_query = st.text_input("🔍 Search Prediction Records", "")

    with col2:
        if st.button("🗑️ Clear History Log", use_container_width=True):
            clear_prediction_history()
            st.rerun()

    # Apply Search Filter
    if search_query:
        mask = df_hist.astype(str).apply(lambda row: row.str.contains(search_query, case=False).any(), axis=1)
        df_display = df_hist[mask]
    else:
        df_display = df_hist

    st.markdown(f"**Total Recorded Entries**: `{len(df_display)}`")
    st.dataframe(df_display, use_container_width=True)

    # Download CSV
    csv_bytes = df_display.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download History CSV",
        data=csv_bytes,
        file_name="prediction_history.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True
    )

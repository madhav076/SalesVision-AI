"""
Leaderboard Table Component Module for SalesVision AI.
Provides styled HTML and Streamlit table renderers for model comparisons and benchmarks.
"""

import streamlit as st
import pandas as pd

def render_model_leaderboard(df_comp: pd.DataFrame) -> None:
    """Renders formatted enterprise model leaderboard table with rank badges."""
    if df_comp.empty:
        st.info("No model evaluation data available.")
        return

    df_display = df_comp.copy()
    
    # Sort by R2 or RMSE
    if "CrossVal_R2_Mean" in df_display.columns:
        df_display = df_display.sort_values("CrossVal_R2_Mean", ascending=False).reset_index(drop=True)
    elif "Test_R2" in df_display.columns:
        df_display = df_display.sort_values("Test_R2", ascending=False).reset_index(drop=True)

    df_display.index = df_display.index + 1
    df_display.index.name = "Rank"

    # Display clean table
    st.dataframe(
        df_display,
        use_container_width=True,
        column_config={
            "Model": st.column_config.TextColumn("Model Name", width="medium"),
            "CrossVal_R2_Mean": st.column_config.NumberColumn("CV R² Score", format="%.4f"),
            "Test_R2": st.column_config.NumberColumn("Test R²", format="%.4f"),
            "Test_RMSE": st.column_config.NumberColumn("RMSE", format="%.2f"),
            "Test_MAE": st.column_config.NumberColumn("MAE", format="%.2f"),
            "Test_MAPE": st.column_config.NumberColumn("MAPE (%)", format="%.2f%%"),
            "Fit_Time_Sec": st.column_config.NumberColumn("Training Time (s)", format="%.3f"),
        }
    )

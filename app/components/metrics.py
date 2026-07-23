"""
Metrics & Status Badge Component Module for SalesVision AI.
Provides badge renderers, metric indicators, and R² score status blocks.
"""

import streamlit as st

def render_status_badge(status: str = "Active", badge_type: str = "success") -> None:
    """Renders formatted status badge pill."""
    class_map = {
        "success": "badge-success",
        "warning": "badge-warning",
        "danger": "badge-danger",
        "primary": "badge-primary"
    }
    badge_class = class_map.get(badge_type, "badge-primary")
    st.markdown(f'<span class="{badge_class}">{status}</span>', unsafe_allow_html=True)

def render_r2_metric(r2_score: float = 0.9200, model_name: str = "Gradient Boosting") -> None:
    """Renders sleek model evaluation R² metric block."""
    color = "#22C55E" if r2_score >= 0.80 else "#F59E0B" if r2_score >= 0.50 else "#EF4444"
    st.markdown(
'<div style="background: rgba(17, 24, 39, 0.7); border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; padding: 1rem; text-align: center;">'
'<div style="font-size: 0.75rem; color: #9CA3AF; text-transform: uppercase; font-weight: 600;">Model Evaluation R² Score</div>'
f'<div style="font-size: 2rem; font-weight: 800; color: {color}; margin: 0.2rem 0;">{r2_score:.4f}</div>'
f'<div style="font-size: 0.75rem; color: #3B82F6;">{model_name} Engine</div>'
'</div>',
        unsafe_allow_html=True
    )

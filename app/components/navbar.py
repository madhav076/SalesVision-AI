"""
Top Navigation Bar Component for SalesVision AI.
Provides enterprise navbar with global search, system status, date, notifications, theme toggle, and user profile avatar.
"""

import datetime
import streamlit as st

def render_navbar(active_page: str = "Dashboard") -> None:
    """Renders sleek top navbar across pages."""
    current_date = datetime.date.today().strftime("%A, %b %d, %Y")
    
    # Strip all leading spaces from HTML string so Markdown never parses inner tags as indented code blocks (4+ spaces)
    navbar_html = (
'<div class="navbar-container">'
'<div style="display: flex; align-items: center; gap: 1rem;">'
'<div class="navbar-search">'
'<span>🔍</span>'
'<input type="text" placeholder="Search predictions, models, data (Ctrl+K)..." />'
'</div>'
'</div>'
'<div class="navbar-right">'
'<div class="nav-badge">'
'<span class="nav-badge-dot"></span>'
'<span>ML Model v2.0 Online</span>'
'</div>'
f'<div style="font-size: 0.8rem; color: #9CA3AF; font-weight: 500;">📅 {current_date}</div>'
'<div style="background: rgba(255,255,255,0.05); padding: 0.3rem 0.6rem; border-radius: 8px; font-size: 0.8rem; color: #9CA3AF; border: 1px solid rgba(255,255,255,0.08);">🌙 Dark SaaS</div>'
'<div style="position: relative; cursor: pointer;" title="3 Active AI Insights">'
'<span style="font-size: 1.1rem;">🔔</span>'
'<span style="position: absolute; top: -4px; right: -4px; background: #EF4444; color: white; border-radius: 50%; width: 14px; height: 14px; font-size: 0.65rem; display: flex; align-items: center; justify-content: center; font-weight: 700;">3</span>'
'</div>'
'<div class="user-profile">'
'<div class="avatar">VP</div>'
'<div>'
'<div style="font-size: 0.85rem; font-weight: 700; color: #FFFFFF; line-height: 1;">Alex Morgan</div>'
'<div style="font-size: 0.7rem; color: #9CA3AF;">Senior VP Analytics</div>'
'</div>'
'</div>'
'</div>'
'</div>'
    )
    
    st.markdown(navbar_html, unsafe_allow_html=True)

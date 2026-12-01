"""
STOCKSENSE v2.0 - Stock Trend Analysis & Forecasting (Streamlit)

Run:
    pip install -r requirements.txt
    streamlit run app.py
"""
import streamlit as st

# set_page_config must be the first Streamlit call
st.set_page_config(page_title="STOCKSENSE", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")

from stocksense.config import STEP_LABELS
from stocksense.styles import CSS
from stocksense.state import init_state, toggle_profile
from stocksense.views.profile import render_profile_menu, render_add_holdings, render_portfolio
from stocksense.views.step1_data import render_step1
from stocksense.views.step2_eda import render_step2
from stocksense.views.step3_training import render_step3
from stocksense.views.step4_forecast import render_step4

st.markdown(CSS, unsafe_allow_html=True)
init_state()

with st.sidebar:
    st.markdown("### 🔑 Alpha Vantage API Key")
    st.text_input("Paste your key", type="password", key="av_key",
                  help="Used as the independent 2nd price source to cross-check Yahoo Finance. "
                       "Free key: alphavantage.co/support/#api-key. The key stays in memory only.")
    st.caption("Tip: to set it permanently, add ALPHAVANTAGE_API_KEY to .streamlit/secrets.toml "
               "or as an environment variable.")

col_header, col_icon = st.columns([12, 1])
with col_header:
    st.markdown('<p class="big-font"><span class="logo-icon">📈</span> STOCKSENSE</p>', unsafe_allow_html=True)
with col_icon:
    st.button("👤", key="profile_circle_btn", on_click=toggle_profile)
st.divider()

view = st.session_state.profile_view
if view == "menu":
    render_profile_menu()
elif view == "add":
    render_add_holdings()
elif view == "portfolio":
    render_portfolio()
else:
    step = st.session_state.step
    st.progress(step / 4, text=f"Step {step}/4 — {STEP_LABELS[step - 1]}")
    if step == 1:
        render_step1()
    elif step == 2:
        render_step2()
    elif step == 3:
        render_step3()
    else:
        render_step4()

"""Streamlit session state and callbacks."""
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

from .config import PORTFOLIO_COLS
from .portfolio import load_portfolio, save_portfolio


def init_state():
    """Create all session-state keys on first run."""
    today = datetime.now().date()
    defaults = {
        "step": 1, "df": None, "ticker_name": "Dataset", "info": {}, "is_csv": False,
        "csv_sig": None, "model_results": None, "date_preset": "1 Year",
        "custom_start": today - timedelta(days=365), "custom_end": today,
        "profile_view": None, "news_mood": "Neutral", "news_summary": None,
        "price_source": "Yahoo Finance", "price_check": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if "portfolio" not in st.session_state:
        st.session_state.portfolio = load_portfolio()


def go_to(step):
    st.session_state.step = step


def next_step():
    st.session_state.step += 1


def set_view(view):
    st.session_state.profile_view = view


def toggle_profile():
    st.session_state.profile_view = "menu" if st.session_state.profile_view is None else None


def reset_app():
    st.session_state.step = 1
    st.session_state.df = None
    st.session_state.info = {}
    st.session_state.model_results = None
    st.session_state.news_mood = "Neutral"
    st.session_state.csv_sig = None


def clear_portfolio():
    st.session_state.portfolio = pd.DataFrame(columns=PORTFOLIO_COLS)
    save_portfolio(st.session_state.portfolio)


def set_dataset(df, name, info, is_csv, source="Yahoo Finance"):
    st.session_state.news_summary = None
    st.session_state.price_source = source
    st.session_state.price_check = None
    st.session_state.df = df
    st.session_state.ticker_name = name
    st.session_state.info = info
    st.session_state.is_csv = is_csv
    st.session_state.model_results = None
    st.session_state.news_mood = "Neutral"

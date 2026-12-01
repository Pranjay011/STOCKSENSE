"""Portfolio storage (local CSV) and live price lookup."""
import os

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from .config import PORTFOLIO_FILE, PORTFOLIO_COLS


def sanitize_portfolio(df):
    d = df.copy()
    for c in PORTFOLIO_COLS:
        if c not in d.columns:
            d[c] = np.nan
    d["Ticker"] = d["Ticker"].fillna("").astype(str).str.strip().str.upper()
    d["Shares"] = pd.to_numeric(d["Shares"], errors="coerce")
    d["Buy Price"] = pd.to_numeric(d["Buy Price"], errors="coerce")
    d = d.dropna(subset=["Shares", "Buy Price"])
    d = d[(d["Ticker"] != "") & (d["Shares"] > 0) & (d["Buy Price"] > 0)]
    return d[PORTFOLIO_COLS].reset_index(drop=True)


def load_portfolio():
    if os.path.exists(PORTFOLIO_FILE):
        try:
            return sanitize_portfolio(pd.read_csv(PORTFOLIO_FILE))
        except Exception:
            pass
    return pd.DataFrame([
        {"Ticker": "AAPL", "Shares": 10, "Buy Price": 175.00},
        {"Ticker": "MSFT", "Shares": 5, "Buy Price": 380.00},
    ])


def save_portfolio(df):
    try:
        df.to_csv(PORTFOLIO_FILE, index=False)
    except Exception:
        pass


@st.cache_data(ttl=300, show_spinner=False)
def get_last_price(ticker):
    try:
        h = yf.Ticker(ticker).history(period="5d")
        if h is not None and not h.empty:
            return round(float(h["Close"].dropna().iloc[-1]), 2)
    except Exception:
        pass
    return 0.0

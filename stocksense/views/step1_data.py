"""Step 1: choose a data source (Yahoo Finance ticker or CSV upload)."""
import pandas as pd
import streamlit as st

from ..data import (normalize_df, fetch_history, fetch_av_fallback, fetch_info, get_av_key)
from ..state import set_dataset, next_step
from .components import period_selector


def render_step1():
    st.subheader("Step 1: Data Source Selection")
    col1, col2 = st.columns(2)
    with col1:
        source = st.radio("Choose your data source:", ["Fetch from Yahoo Finance", "Upload your CSV Dataset"])
    with col2:
        if source == "Fetch from Yahoo Finance":
            ticker = st.text_input("Enter Stock Ticker (e.g., AAPL, RELIANCE.NS, BTC-USD)", value="AAPL")
            period_selector()
            if st.button("Fetch Live Data", key="fetch_btn"):
                ticker = ticker.strip().upper()
                if not ticker:
                    st.error("Ticker likho.")
                else:
                    with st.spinner("Fetching market data..."):
                        try:
                            source = "Yahoo Finance"
                            try:
                                raw = fetch_history(ticker)
                            except Exception:
                                raw = pd.DataFrame()
                            if raw.empty:  # Yahoo unavailable -> Alpha Vantage fallback
                                raw, source = fetch_av_fallback(ticker), "Alpha Vantage (fallback)"
                            if raw.empty:
                                if get_av_key():
                                    st.error("Invalid Ticker or No data found!")
                                else:
                                    st.error("Invalid Ticker or No data found! (Yahoo Finance returned nothing. "
                                             "Add an Alpha Vantage API key in the sidebar to enable fallback.)")
                            else:
                                df = normalize_df(raw)
                                set_dataset(df, ticker, fetch_info(ticker), False, source)
                                st.session_state.csv_sig = None
                        except Exception as e:
                            st.error(f"Error fetching data: {e}")
        else:
            uploaded = st.file_uploader("Upload CSV file (Date & Close columns required)", type=["csv"])
            period_selector()
            if uploaded is not None:
                sig = (uploaded.name, uploaded.size)
                if st.session_state.csv_sig != sig:
                    try:
                        df = normalize_df(pd.read_csv(uploaded))
                        set_dataset(df, "Uploaded CSV", {}, True, "Uploaded CSV")
                        st.session_state.csv_sig = sig
                    except Exception as e:
                        st.error(f"CSV read error: {e}")

    if st.session_state.df is not None:
        st.divider()
        if st.session_state.is_csv:
            st.success("Successfully uploaded your CSV dataset!")
        else:
            st.success(f"Successfully fetched data for {st.session_state.ticker_name}!")
        st.button("Proceed to EDA (Step 2) ➡️", on_click=next_step, key="next1")

    st.markdown('<p class="disclaimer">⚠️ STOCKSENSE is designed for educational and project purposes only. '
                'It does not provide financial advice. Please conduct your own research or consult a financial '
                'advisor before making any investment decisions.</p>', unsafe_allow_html=True)

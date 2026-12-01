"""Profile menu, Add Holdings and Portfolio Dashboard screens."""
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from ..portfolio import get_last_price, sanitize_portfolio, save_portfolio
from ..state import set_view, clear_portfolio


def render_profile_menu():
    st.subheader("👤 Account & Portfolio Services")
    st.write("Choose an option to manage your investments:\n")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 1️⃣ Add Holdings")
        st.write("Simulate and add new stock positions to your personal portfolio.")
        st.button("➕ Go to Add Holdings", on_click=set_view, args=("add",), key="menu_add")
    with c2:
        st.markdown("### 2️⃣ Portfolio Dashboard")
        st.write("View live metrics, profit/loss analysis, and overall asset distribution.")
        st.button("💼 Go to Portfolio", on_click=set_view, args=("portfolio",), key="menu_pf")
    st.divider()
    st.button("🔙 Back to STOCKSENSE", on_click=set_view, args=(None,), key="menu_back")


def render_add_holdings():
    st.subheader("➕ Add Holdings to Portfolio")
    c1, c2, c3 = st.columns(3)
    ticker = c1.text_input("Stock Ticker", value="TSLA").strip().upper()
    shares = c2.number_input("Shares Quantity", min_value=0.01, value=5.0, step=1.0)
    price = c3.number_input("Buy Price", min_value=0.01, value=200.0)
    if st.button("✅ Confirm & Save Holding", key="confirm_add"):
        if not ticker:
            st.error("Ticker likho.")
        else:
            with st.spinner("Ticker verify ho raha hai..."):
                live = get_last_price(ticker)
            if live <= 0:
                st.error(f"'{ticker}' ka data nahi mila. Ticker check karo (e.g. RELIANCE.NS).")
            else:
                new = pd.DataFrame([{"Ticker": ticker, "Shares": shares, "Buy Price": price}])
                st.session_state.portfolio = pd.concat([st.session_state.portfolio, new], ignore_index=True)
                save_portfolio(st.session_state.portfolio)
                st.success(f"Added {shares:g} shares of {ticker} (current price: {live}).")
    st.divider()
    b1, b2 = st.columns(2)
    b1.button("💼 View Updated Portfolio", on_click=set_view, args=("portfolio",), key="add_to_pf")
    b2.button("🔙 Back to STOCKSENSE", on_click=set_view, args=(None,), key="add_back")


def render_portfolio():
    st.subheader("💼 Full Portfolio Dashboard")
    pdf = st.session_state.portfolio.copy()

    if pdf.empty:
        st.info("Your portfolio is currently empty! Use 'Add Holdings' to insert stock positions.")
    else:
        with st.spinner("Fetching live market values..."):
            pdf["Current Price"] = [get_last_price(t) for t in pdf["Ticker"]]
        failed = pdf.loc[pdf["Current Price"] <= 0, "Ticker"].unique().tolist()
        if failed:
            st.warning("Live price nahi mila: " + ", ".join(failed))

        pdf["Total Invested"] = pdf["Shares"] * pdf["Buy Price"]
        pdf["Current Value"] = pdf["Shares"] * pdf["Current Price"]
        pdf["P&L"] = pdf["Current Value"] - pdf["Total Invested"]
        pdf["P&L %"] = pdf["P&L"] / pdf["Total Invested"].replace(0, np.nan) * 100

        invested, current = pdf["Total Invested"].sum(), pdf["Current Value"].sum()
        pnl = current - invested
        pnl_pct = pnl / invested * 100 if invested > 0 else 0

        p1, p2, p3 = st.columns(3)
        p1.metric("Total Invested Value", f"{invested:,.2f}")
        p2.metric("Current Portfolio Value", f"{current:,.2f}")
        p3.metric("Total Profit / Loss", f"{pnl:,.2f}", f"{pnl_pct:.2f}%")

        valid = pdf[pdf["Current Price"] > 0]
        if not valid.empty:
            best = valid.loc[valid["P&L %"].idxmax()]
            worst = valid.loc[valid["P&L %"].idxmin()]
            q1, q2 = st.columns(2)
            q1.metric("🏆 Best Performer", best["Ticker"], f"{best['P&L %']:.2f}%")
            q2.metric("⚠️ Worst Performer", worst["Ticker"], f"{worst['P&L %']:.2f}%")
        st.caption("Prices har stock ki apni currency me hain (USD / INR etc.), conversion nahi hota.")
        st.divider()

        col_tbl, col_cht = st.columns([2, 1])
        with col_tbl:
            st.write("### 📜 Detailed Holdings Table")
            st.dataframe(pdf.round(2))
            if not valid.empty:
                fig_bar = px.bar(valid, x="Ticker", y="P&L", color="P&L", template="plotly_dark",
                                 color_continuous_scale=["#ff4d4d", "#555555", "#00ff9d"],
                                 color_continuous_midpoint=0, title="Profit / Loss by Holding")
                st.plotly_chart(fig_bar)
        with col_cht:
            st.write("### 🍩 Asset Allocation")
            alloc = pdf.groupby("Ticker", as_index=False)["Current Value"].sum()
            alloc = alloc[alloc["Current Value"] > 0]
            if not alloc.empty:
                fig_pie = px.pie(alloc, values="Current Value", names="Ticker", hole=0.4,
                                 template="plotly_dark")
                st.plotly_chart(fig_pie)

    with st.expander("✏️ Edit / Delete Holdings"):
        edited = st.data_editor(
            st.session_state.portfolio, num_rows="dynamic", key="portfolio_editor",
            column_config={
                "Ticker": st.column_config.TextColumn("Ticker"),
                "Shares": st.column_config.NumberColumn("Shares", min_value=0.0),
                "Buy Price": st.column_config.NumberColumn("Buy Price", min_value=0.0),
            })
        if st.button("💾 Save Changes", key="save_edit"):
            st.session_state.portfolio = sanitize_portfolio(edited)
            save_portfolio(st.session_state.portfolio)
            st.rerun()

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.button("➕ Add More Holdings", on_click=set_view, args=("add",), key="pf_add")
    if c2.button("🔄 Refresh Prices", key="pf_refresh"):
        get_last_price.clear()
        st.rerun()
    c3.button("🗑️ Clear Entire Portfolio", on_click=clear_portfolio, key="pf_clear")
    c4.button("🔙 Back to STOCKSENSE", on_click=set_view, args=(None,), key="pf_back")

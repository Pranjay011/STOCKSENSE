"""Step 2: exploratory data analysis, news sentiment and data-source verification."""
import html

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ..data import filter_df_by_period, add_indicators, verify_prices
from ..news import (fetch_news, analyze_sentiment, summarize_sources, source_bias_flags)
from ..state import go_to, next_step


def render_step2():
    st.subheader(f"Step 2: Exploratory Data Analysis ({st.session_state.ticker_name})")
    full = st.session_state.df
    if full is None:
        st.warning("Pehle Step 1 me data load karo.")
        st.button("⬅️ Back to Step 1", on_click=go_to, args=(1,), key="s2_back_none")
        return

    df = filter_df_by_period(full)
    if df is None or len(df) < 2:
        st.error("Selected period me data nahi hai. Step 1 me period badlo.")
        st.button("⬅️ Back to Step 1", on_click=go_to, args=(1,), key="s2_back_empty")
        return
    df = add_indicators(df)

    # ---- Key metrics ----
    info = st.session_state.info or {}
    cur = info.get("currency", "") if info else ""
    last = float(df["Close"].iloc[-1])
    day_chg = (last / float(df["Close"].iloc[-2]) - 1) * 100
    m1, m2, m3 = st.columns(3)
    m1.metric("Current Price", f"{last:,.2f} {cur}", f"{day_chg:.2f}%")
    mcap = info.get("market_cap") if info else None
    m2.metric("Market Cap", f"{mcap:,}" if isinstance(mcap, (int, float)) else "N/A")
    m3.metric("Period High / Low", f"{df['Close'].max():,.1f} / {df['Close'].min():,.1f}")
    st.divider()

    # ---- News NLP (computed first so verdict can use it) ----
    news_rows, counts, avg_score = [], {"Positive": 0, "Negative": 0, "Neutral": 0}, 0.0
    if not st.session_state.is_csv:
        with st.spinner("Fetching latest news and analyzing market mood..."):
            items = fetch_news(st.session_state.ticker_name, (st.session_state.info or {}).get("name"))
            news_rows, counts, mood, avg_score = analyze_sentiment(items)
            st.session_state.news_mood = mood if news_rows else "Neutral"
    else:
        st.session_state.news_mood = "Neutral"

    src_summary = summarize_sources(news_rows) if news_rows else []
    bias_flags = source_bias_flags(src_summary) if news_rows else []
    st.session_state.news_summary = (None if st.session_state.is_csv else
                                     {"rows": news_rows, "counts": counts, "avg": avg_score,
                                      "sources": src_summary, "flags": bias_flags})
    price_checks = []
    if not st.session_state.is_csv:
        price_checks = verify_prices(full, st.session_state.ticker_name, st.session_state.price_source)
    st.session_state.price_check = price_checks

    tab_price, tab_candle, tab_ind, tab_news, tab_stats, tab_sources = st.tabs(
        ["📈 Price & Trend", "🕯️ Candlestick", "📊 RSI & MACD", "📰 News Sentiment", "📋 Statistics",
         "🔍 Data Sources"])

    with tab_price:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["Date"], y=df["BB_up"], line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=df["Date"], y=df["BB_low"], fill="tonexty", line=dict(width=0),
                                 fillcolor="rgba(150,150,255,0.10)", name="Bollinger Band", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name="Price", line=dict(color="#00ff9d")))
        fig.add_trace(go.Scatter(x=df["Date"], y=df["MA20"], name="MA 20", line=dict(color="orange", width=1)))
        fig.add_trace(go.Scatter(x=df["Date"], y=df["MA50"], name="MA 50", line=dict(color="cyan", width=1)))
        fig.update_layout(title=f"Price Trend with Moving Averages ({st.session_state.date_preset})",
                          template="plotly_dark")
        st.plotly_chart(fig)
        if "Volume" in df.columns and df["Volume"].fillna(0).sum() > 0:
            fig_v = px.bar(df, x="Date", y="Volume", title="Trading Volume", template="plotly_dark")
            fig_v.update_traces(marker_color="#4CAF50")
            st.plotly_chart(fig_v)

    with tab_candle:
        if all(c in df.columns for c in ("Open", "High", "Low")):
            fig_c = go.Figure(go.Candlestick(x=df["Date"], open=df["Open"], high=df["High"],
                                             low=df["Low"], close=df["Close"], name="OHLC"))
            fig_c.add_trace(go.Scatter(x=df["Date"], y=df["MA20"], name="MA 20", line=dict(color="orange", width=1)))
            fig_c.update_layout(title="Candlestick Chart", template="plotly_dark",
                                xaxis_rangeslider_visible=False)
            st.plotly_chart(fig_c)
        else:
            st.info("Candlestick ke liye CSV me Open, High, Low columns chahiye.")

    with tab_ind:
        fig_rsi = px.line(df, x="Date", y="RSI", title=f"Relative Strength Index (RSI - {st.session_state.date_preset})",
                          template="plotly_dark")
        fig_rsi.add_hline(y=70, line_dash="dash", line_color="red")
        fig_rsi.add_hline(y=30, line_dash="dash", line_color="green")
        st.plotly_chart(fig_rsi)

        fig_m = go.Figure()
        fig_m.add_trace(go.Bar(x=df["Date"], y=df["MACD_hist"], name="Histogram", marker_color="gray"))
        fig_m.add_trace(go.Scatter(x=df["Date"], y=df["MACD"], name="MACD", line=dict(color="#00ff9d")))
        fig_m.add_trace(go.Scatter(x=df["Date"], y=df["MACD_signal"], name="Signal", line=dict(color="orange")))
        fig_m.update_layout(title="MACD (12, 26, 9)", template="plotly_dark")
        st.plotly_chart(fig_m)

        rsi_now = df["RSI"].iloc[-1]
        notes = []
        if not np.isnan(rsi_now):
            state = "Overbought (>70)" if rsi_now > 70 else "Oversold (<30)" if rsi_now < 30 else "Neutral zone"
            notes.append(f"**RSI:** {rsi_now:.1f} → {state}")
        if not np.isnan(df["MA50"].iloc[-1]):
            notes.append("**MA20 vs MA50:** " + ("MA20 upar (bullish)" if df["MA20"].iloc[-1] > df["MA50"].iloc[-1]
                                                  else "MA20 neeche (bearish)"))
        notes.append("**MACD:** " + ("MACD > Signal (bullish)" if df["MACD"].iloc[-1] > df["MACD_signal"].iloc[-1]
                                     else "MACD < Signal (bearish)"))
        st.info("  \n".join(notes))

    with tab_news:
        st.subheader("📰 Live News Sentiment Analysis (NLP)")
        if st.session_state.is_csv:
            st.info("Live News Sentiment CSV ke liye available nahi hai. Sentiment Neutral set hai.")
        elif not news_rows:
            st.info("Recent news nahi mili. Sentiment Neutral set hai.")
        else:
            col_news, col_mood = st.columns([5, 3])
            with col_mood:
                st.write("#### 📊 Market Mood")
                st.metric("Overall Mood", st.session_state.news_mood, f"avg score {avg_score:+.2f}",
                          delta_color="off")
                mood_df = pd.DataFrame(list(counts.items()), columns=["Sentiment", "Count"])
                fig_mood = px.pie(mood_df, values="Count", names="Sentiment", hole=0.5, template="plotly_dark",
                                  color="Sentiment", color_discrete_map={
                                      "Positive": "#00ff9d", "Negative": "#ff4d4d", "Neutral": "gray"})
                st.plotly_chart(fig_mood)
            with col_news:
                st.write("#### 🗞️ Recent Headlines Analysis")
                for item in news_rows[:12]:
                    title = html.escape(item["Headline"])
                    link = html.escape(item["Link"], quote=True)
                    head = (f'<a href="{link}" target="_blank" style="color:white; text-decoration:none;">{title}</a>'
                            if link else f'<span style="color:white;">{title}</span>')
                    st.markdown(f"""
                        <div class="news-box {item['Class']}">
                            <b style="font-size:16px;">{item['Icon']} {item['Sentiment']}</b><br>
                            {head}<br>
                            <span style="color:#a0a0a0; font-size:13px;">via {html.escape(str(item['Publisher']))} · {html.escape(str(item['Source']))}</span>
                        </div>
                    """, unsafe_allow_html=True)
                if len(news_rows) > 12:
                    st.caption(f"Showing 12 of {len(news_rows)} headlines (all are used in the mood score).")

    with tab_stats:
        c1, c2 = st.columns(2)
        with c1:
            st.write("#### Close Price Summary")
            st.dataframe(df["Close"].describe().round(2).to_frame("Close"))
        with c2:
            fig_h = px.histogram(df.dropna(subset=["Daily Return %"]), x="Daily Return %", nbins=40,
                                 title="Daily Returns Distribution", template="plotly_dark")
            st.plotly_chart(fig_h)
        st.write("#### Recent Data")
        cols = [c for c in ["Date", "Open", "High", "Low", "Close", "Volume", "RSI"] if c in df.columns]
        st.dataframe(df[cols].tail(15).round(2))

    with tab_sources:
        st.subheader("🔍 Data Sources & Verification")
        if st.session_state.is_csv:
            st.info("This analysis uses your uploaded CSV dataset, so no external price source was used.")
        else:
            st.write("#### 💹 Price Data")
            last_d = full["Date"].iloc[-1].date()
            price_tbl = [{"Source": st.session_state.price_source, "Role": "Primary", "Status": "Loaded",
                          "Last Date": str(last_d), "Last Close": float(full["Close"].iloc[-1]),
                          "Diff %": np.nan, "Note": ""}]
            price_tbl += [{"Source": c["Source"], "Role": "Cross-check", "Status": c["Status"],
                           "Last Date": c["Last Date"], "Last Close": c["Last Close"], "Diff %": c["Diff %"],
                           "Note": c.get("Note", "")} for c in price_checks]
            st.dataframe(pd.DataFrame(price_tbl))
            statuses = [c["Status"] for c in price_checks]
            if not price_checks:
                st.warning("Prices come from Alpha Vantage (fallback), so there is no second source to compare with.")
            elif "Consistent" in statuses:
                st.success("Price data matches Alpha Vantage (last 5 closes within tolerance).")
            elif "Differs" in statuses:
                st.warning("Yahoo Finance and Alpha Vantage prices differ by more than the tolerance. "
                           "Review the data before relying on it.")
            elif "No API key" in statuses:
                st.info("Price cross-check is off. Open the sidebar (arrow at the top-left) and paste a free "
                        "Alpha Vantage API key to verify Yahoo Finance prices.")
            else:
                st.warning("Alpha Vantage could not verify these prices, so they are unverified. "
                           + (price_checks[0].get("Note") or ""))

            st.write("#### 📰 News Sources")
            if src_summary:
                st.dataframe(pd.DataFrame(src_summary))
                for fl in bias_flags:
                    st.warning(fl)
            else:
                st.info("No news source responded, so sentiment is set to Neutral.")
        st.caption("STOCKSENSE does not depend on a single provider: prices are cross-checked against independent "
                   "sources, news is pulled from several independent feeds, and the news mood is the average of "
                   "per-source scores (each source has equal weight), so no single source can decide the result.")

    st.divider()
    b1, b2 = st.columns(2)
    b1.button("⬅️ Back", on_click=go_to, args=(1,), key="s2_back")
    b2.button("Proceed to Model Training (Step 3) ➡️", on_click=next_step, key="next2")

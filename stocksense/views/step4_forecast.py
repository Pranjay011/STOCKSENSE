"""Step 4: forecast, combined verdict, CSV / PDF export."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ..data import filter_df_by_period, add_indicators, verification_text
from ..models import forecast_future, combine_verdict, results_table
from ..report import REPORTLAB_OK, cached_pdf_report
from ..state import go_to, reset_app


def render_step4():
    st.subheader("Step 4: Final Prediction & Dashboard")
    results = st.session_state.model_results
    if not results:
        st.warning("Please train a model in Step 3 first!")
        st.button("⬅️ Back to Step 3", on_click=go_to, args=(3,), key="s4_back_none")
        return

    names = list(results.keys())
    best = min(names, key=lambda k: results[k]["metrics"]["mae"])
    c1, c2 = st.columns(2)
    sel = c1.selectbox("Model", names, index=names.index(best))
    horizon = c2.select_slider("Forecast horizon (days)", options=[5, 7, 14, 30], value=7)
    res = results[sel]
    m = res["metrics"]
    freq = "D" if st.session_state.ticker_name.upper().endswith("-USD") else "B"
    fc = forecast_future(res, horizon, freq)
    test = res["test_df"]
    last_close = float(res["history"][-1])

    col_graph, col_result = st.columns([2, 1])
    with col_graph:
        hist_df = res["data"].tail(len(test) + 30)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hist_df["Date"], y=hist_df["Close"], name="Actual Price",
                                 line=dict(color="gray")))
        fig.add_trace(go.Scatter(x=test["Date"], y=test["Predicted"], name="Model (unseen test data)",
                                 line=dict(color="#00ff9d", dash="dash")))
        fig.add_trace(go.Scatter(x=fc["Date"].tolist() + fc["Date"].tolist()[::-1],
                                 y=fc["Upper"].tolist() + fc["Lower"].tolist()[::-1],
                                 fill="toself", fillcolor="rgba(243,156,18,0.15)",
                                 line=dict(color="rgba(0,0,0,0)"), name="~90% range", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=[res["last_date"]] + fc["Date"].tolist(),
                                 y=[last_close] + fc["Forecast"].tolist(),
                                 name=f"{horizon}-day Forecast", mode="lines+markers",
                                 line=dict(color="orange")))
        fig.update_layout(title=f"Actual vs Predicted + Forecast ({st.session_state.date_preset})",
                          template="plotly_dark")
        st.plotly_chart(fig)

        st.write("### 🔎 Recent 5 Days (Actual vs Predicted)")
        ev = test.tail(5).copy()
        ev["Error %"] = np.abs(ev["Close"] - ev["Predicted"]) / ev["Close"] * 100
        ev["Date"] = ev["Date"].dt.strftime("%Y-%m-%d")
        st.table(ev[["Date", "Close", "Predicted", "Error %"]].round(4))

    with col_result:
        chg = fc["Forecast"].iloc[-1] / last_close - 1
        thr = 0.0005 * horizon
        model_dir = "Bullish" if chg > thr else "Bearish" if chg < -thr else "Flat"
        mood = st.session_state.news_mood
        verdict, color = combine_verdict(model_dir, mood)

        rsi_txt = ""
        try:
            rsi = add_indicators(filter_df_by_period(st.session_state.df))["RSI"].iloc[-1]
            if not np.isnan(rsi):
                rsi_txt = f" | RSI: {rsi:.0f}"
        except Exception:
            pass

        st.markdown(f"""
            <div style='background-color:#1e2124; padding:25px; border-radius:15px; border: 3px solid {color}; text-align:center;'>
                <p style='color:#a0a0a0; font-size:16px; margin-bottom:5px;'>COMBINED MARKET VERDICT</p>
                <h2 style='color:{color}; font-size: 30px; margin:0px;'>{verdict}</h2>
                <p style='color:white; margin-top:10px; font-size:14px;'>Model: {model_dir} ({chg*100:+.2f}% in {horizon}d) | News: {mood}{rsi_txt}</p>
                <p style='color:#a0a0a0; margin-top:5px; font-size:12px;'>Direction Accuracy (test): <b>{m['dir_acc']:.1f}%</b> | Accuracy: <b>{m['accuracy']:.1f}%</b></p>
            </div>
        """, unsafe_allow_html=True)

        st.write("")
        st.write("#### 🗓️ Forecast Table")
        show = fc.copy()
        show["Date"] = show["Date"].dt.strftime("%Y-%m-%d")
        st.dataframe(show.round(2))

        safe = "".join(ch for ch in st.session_state.ticker_name if ch.isalnum() or ch in "-_.") or "data"

        # Single CSV for BI / data-visualization tools (Power BI, Tableau, Excel...)
        export_df = res["data"].rename(columns={"Close": "Actual_Close"}).merge(
            test[["Date", "Predicted"]].rename(columns={"Predicted": "Model_Prediction"}), on="Date", how="left")
        fc_ex = fc.rename(columns={"Forecast": "Forecast_Close", "Lower": "Forecast_Lower",
                                   "Upper": "Forecast_Upper"})
        export_df = pd.concat([export_df, fc_ex], ignore_index=True)
        export_df["Date"] = pd.to_datetime(export_df["Date"]).dt.strftime("%Y-%m-%d")
        export_df.insert(0, "Model", sel)
        export_df.insert(0, "Ticker", st.session_state.ticker_name)
        st.download_button("⬇️ Export CSV (for Data Visualization tools)",
                           data=export_df.round(4).to_csv(index=False).encode("utf-8"),
                           file_name=f"{safe}_analysis_data.csv", mime="text/csv", key="dl_csv")

        # One-page PDF summary report
        if REPORTLAB_OK:
            try:
                f_df = filter_df_by_period(st.session_state.df)
                info_ = st.session_state.info or {}
                pdf_bytes = cached_pdf_report({
                    "ticker": st.session_state.ticker_name,
                    "name": info_.get("name", st.session_state.ticker_name),
                    "currency": info_.get("currency", ""),
                    "market_cap": info_.get("market_cap"),
                    "is_csv": bool(st.session_state.is_csv),
                    "period": st.session_state.date_preset,
                    "range": f"{f_df['Date'].min().date()} to {f_df['Date'].max().date()}",
                    "price_df": add_indicators(f_df),
                    "news": st.session_state.news_summary, "mood": mood,
                    "price_source_text": verification_text(st.session_state.price_source,
                                                           st.session_state.price_check or []),
                    "models": results_table(results), "selected_model": sel,
                    "train_info": (m["n_train"], m["n_test"]),
                    "verdict": verdict, "verdict_color": color, "model_dir": model_dir,
                    "change_pct": float(chg * 100), "horizon": int(horizon),
                    "fc": fc, "test_df": test[["Date", "Close", "Predicted"]],
                    "hist_tail": res["data"].tail(60), "last_close": last_close,
                    "last_date": res["last_date"],
                })
                st.download_button("📄 Download PDF Summary Report", data=pdf_bytes,
                                   file_name=f"{safe}_summary_report.pdf", mime="application/pdf", key="dl_pdf")
            except Exception as e:
                st.error(f"PDF report could not be generated: {e}")
        else:
            st.info("PDF report ke liye run karo: pip install reportlab")
        st.write("")
        st.button("⬅️ Back to Step 3", on_click=go_to, args=(3,), key="s4_back")
        st.button("🔄 Start New Prediction", on_click=reset_app, key="reset_btn")

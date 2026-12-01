"""Step 3: train and compare ML models."""
import streamlit as st

from ..config import MIN_ROWS, MODEL_NAMES, COMPARE_ALL
from ..data import filter_df_by_period
from ..models import train_and_evaluate, results_table
from ..state import go_to, next_step


def render_step3():
    st.subheader("Step 3: Machine Learning Model Training")
    df = filter_df_by_period(st.session_state.df)
    if df is None:
        st.warning("Pehle Step 1 me data load karo.")
        st.button("⬅️ Back to Step 1", on_click=go_to, args=(1,), key="s3_back_none")
        return
    n = len(df)
    if n < MIN_ROWS:
        st.error(f"Training ke liye kam se kam {MIN_ROWS} rows chahiye (abhi {n}). "
                 "Step 1 me bada period (1 Year / 5 Years / Max) chuno.")
        st.button("⬅️ Back to Step 1", on_click=go_to, args=(1,), key="s3_back_err")
        return

    model_choice = st.selectbox("Choose Model:", MODEL_NAMES + [COMPARE_ALL])

    if st.button(f"Train {model_choice} Now ⚙️", key="train_btn"):
        names = MODEL_NAMES if model_choice == COMPARE_ALL else [model_choice]
        results = {}
        prog = st.progress(0.0, text="Training...")
        for i, nm in enumerate(names):
            prog.progress(i / len(names), text=f"Training {nm}...")
            try:
                results[nm] = train_and_evaluate(df["Date"], df["Close"], nm, 0.2)
            except Exception as e:
                st.error(f"{nm}: {e}")
        prog.empty()
        if results:
            st.session_state.model_results = results
            st.success(f"{', '.join(results.keys())} trained successfully! 🎉")

    results = st.session_state.model_results
    if results:
        st.divider()
        best = min(results, key=lambda k: results[k]["metrics"]["mae"])
        bm = results[best]["metrics"]
        st.write(f"### 🏆 Best Model (lowest MAE): {best}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy (100-MAPE)", f"{bm['accuracy']:.2f}%")
        m2.metric("Direction Accuracy", f"{bm['dir_acc']:.1f}%")
        m3.metric("Precision (Up days)", f"{bm['precision']:.1f}%")
        m4.metric("Recall (Up days)", f"{bm['recall']:.1f}%")
        st.write("### 📊 Model Comparison (out-of-sample test data)")
        st.dataframe(results_table(results))
        st.divider()
        st.button("View Final Trend & Dashboard (Step 4) 🚀", on_click=next_step, key="next3")

    st.button("⬅️ Back", on_click=go_to, args=(2,), key="s3_back")

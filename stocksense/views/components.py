"""Small reusable UI widgets."""
import streamlit as st

from ..config import PERIOD_OPTIONS


def period_selector():
    preset = st.selectbox("📅 Select Time Period Range:", PERIOD_OPTIONS,
                          index=PERIOD_OPTIONS.index(st.session_state.date_preset))
    st.session_state.date_preset = preset
    if preset == "Custom Date Range":
        c1, c2 = st.columns(2)
        st.session_state.custom_start = c1.date_input("Start Date", st.session_state.custom_start)
        st.session_state.custom_end = c2.date_input("End Date", st.session_state.custom_end)
        if st.session_state.custom_start >= st.session_state.custom_end:
            st.error("Start Date, End Date se pehle honi chahiye.")

"""Data loading (Yahoo Finance / Alpha Vantage / CSV), cleaning and technical indicators."""
import os
import json
import urllib.parse
import urllib.request
from datetime import timedelta

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

from .config import PERIOD_DAYS


def normalize_df(raw):
    """Any dataframe -> clean dataframe with Date, Close (+ Open/High/Low/Volume if present)."""
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).strip() for c in df.columns]
    lower = {c.lower(): c for c in df.columns}

    date_col = next((lower[k] for k in ("date", "datetime", "timestamp", "time") if k in lower), None)
    if date_col is None:
        date_col = df.columns[0]

    close_col = next((lower[k] for k in ("close", "adj close", "close price", "price") if k in lower), None)
    if close_col is None:
        raise ValueError("CSV me 'Close' column nahi mila. Columns: " + ", ".join(df.columns))

    dates = pd.to_datetime(df[date_col], errors="coerce")
    if getattr(dates.dt, "tz", None) is not None:
        dates = dates.dt.tz_localize(None)

    out = pd.DataFrame({"Date": dates.dt.normalize()})
    out["Close"] = pd.to_numeric(df[close_col], errors="coerce")
    for name in ("Open", "High", "Low", "Volume"):
        if name.lower() in lower:
            out[name] = pd.to_numeric(df[lower[name.lower()]], errors="coerce")

    out = out.dropna(subset=["Date", "Close"])
    out = out[out["Close"] > 0]
    out = out.sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    if len(out) < 2:
        raise ValueError("Valid rows bahut kam hain (Date aur Close columns check karo).")
    return out


@st.cache_data(ttl=900, show_spinner=False)
def fetch_history(ticker):
    df = yf.Ticker(ticker).history(period="max")
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    return df.reset_index()


AV_SUFFIX_MAP = {".NS": ".BSE", ".BO": ".BSE", ".L": ".LON", ".TO": ".TRT", ".V": ".TRV",
                 ".DE": ".DEX", ".SS": ".SHH", ".SZ": ".SHZ"}


def get_av_key():
    """Alpha Vantage API key: Streamlit secrets -> environment variable -> sidebar."""
    getters = (lambda: st.secrets["ALPHAVANTAGE_API_KEY"],
               lambda: os.environ.get("ALPHAVANTAGE_API_KEY", ""),
               lambda: st.session_state.get("av_key", ""))
    for g in getters:
        try:
            v = str(g() or "").strip()
            if v:
                return v
        except Exception:
            pass
    return ""


def av_symbol(ticker):
    """Yahoo ticker -> (Alpha Vantage symbol, note). Returns (None, reason) when unsupported."""
    t = ticker.strip().upper()
    if not t or t.startswith("^") or "=" in t or t.endswith("-USD"):
        return None, "Alpha Vantage cross-check supports stocks/ETFs only (not indices, crypto or futures)"
    for yh, av in AV_SUFFIX_MAP.items():
        if t.endswith(yh):
            note = "same company on BSE" if av == ".BSE" else ""
            return t[: -len(yh)] + av, note
    return t, ""


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_alphavantage(symbol, key, size="compact"):
    """Independent price source (Alpha Vantage TIME_SERIES_DAILY). Raises RuntimeError with the reason on
    failure, so errors/rate-limit replies are never cached. Free tier = 25 requests/day, hence the cache."""
    url = ("https://www.alphavantage.co/query?function=TIME_SERIES_DAILY&outputsize="
           f"{size}&symbol={urllib.parse.quote(symbol)}&apikey={urllib.parse.quote(key)}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read())
    except Exception as e:
        raise RuntimeError(f"Could not reach Alpha Vantage ({type(e).__name__})")
    ts = data.get("Time Series (Daily)")
    if not ts:
        msg = data.get("Error Message") or data.get("Note") or data.get("Information") or "Empty response"
        raise RuntimeError(str(msg)[:160])
    rows = [{"Date": d, "Open": v.get("1. open"), "High": v.get("2. high"), "Low": v.get("3. low"),
             "Close": v.get("4. close"), "Volume": v.get("5. volume")} for d, v in ts.items()]
    return pd.DataFrame(rows)


def fetch_av_fallback(ticker):
    """Primary-source fallback when Yahoo returns nothing: try full history, then the last 100 days."""
    key, (sym, _) = get_av_key(), av_symbol(ticker)
    if not key or not sym:
        return pd.DataFrame()
    for size in ("full", "compact"):
        try:
            return fetch_alphavantage(sym, key, size)
        except Exception:
            continue
    return pd.DataFrame()


def verify_prices(df, ticker, primary):
    """Cross-check the last 5 common closes of the primary source (Yahoo Finance) against Alpha Vantage."""
    row = {"Source": "Alpha Vantage", "Status": "Unavailable", "Last Date": "-", "Last Close": np.nan,
           "Diff %": np.nan, "Note": ""}
    if str(primary).startswith("Alpha Vantage"):
        return []  # Alpha Vantage is already the primary source, so there is nothing independent to compare
    key = get_av_key()
    if not key:
        row.update({"Status": "No API key", "Note": "Add a free Alpha Vantage key to enable price cross-check"})
        return [row]
    sym, note = av_symbol(ticker)
    if not sym:
        row.update({"Status": "Not supported", "Note": note})
        return [row]
    try:
        other = normalize_df(fetch_alphavantage(sym, key, "compact"))
        m = df[["Date", "Close"]].merge(other[["Date", "Close"]], on="Date", suffixes=("", "_o")).tail(5)
        if m.empty:
            row.update({"Status": "No overlapping dates", "Note": "Alpha Vantage returned no matching dates"})
        else:
            tol = 1.0 if note else 0.5  # different exchange listing -> slightly wider tolerance
            diff = float((np.abs(m["Close"] - m["Close_o"]) / m["Close_o"] * 100).mean())
            row.update({"Status": "Consistent" if diff <= tol else "Differs",
                        "Last Date": str(m["Date"].iloc[-1].date()),
                        "Last Close": float(m["Close_o"].iloc[-1]), "Diff %": round(diff, 3),
                        "Note": (f"Compared with {sym} ({note}); " if note else "") + f"tolerance {tol}%"})
    except Exception as e:
        row["Note"] = str(e)[:160]
    return [row]


def verification_text(source, checks):
    if not checks:
        return str(source)
    parts = []
    for c in checks:
        d = c.get("Diff %")
        parts.append(f"{c['Source']}: {c['Status']}" + (f" ({d:.2f}% diff)" if d == d and d is not None else ""))
    return f"{source} | Cross-check - " + "; ".join(parts)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_info(ticker):
    out = {"market_cap": None, "currency": "USD", "name": ticker}
    try:
        t = yf.Ticker(ticker)
        try:
            fi = t.fast_info
            try:
                out["currency"] = fi["currency"] or "USD"
            except Exception:
                pass
            try:
                out["market_cap"] = fi["market_cap"]
            except Exception:
                pass
        except Exception:
            pass
        try:
            info = t.info or {}
            out["name"] = info.get("longName") or info.get("shortName") or ticker
            if out["market_cap"] is None:
                out["market_cap"] = info.get("marketCap")
            if info.get("currency"):
                out["currency"] = info["currency"]
        except Exception:
            pass
    except Exception:
        pass
    return out


def filter_df_by_period(df):
    if df is None:
        return None
    preset = st.session_state.date_preset
    if preset == "Max Range":
        return df.copy()
    if preset in PERIOD_DAYS:
        latest = df["Date"].max()
        return df[df["Date"] >= latest - timedelta(days=PERIOD_DAYS[preset])].copy()
    start = pd.Timestamp(st.session_state.custom_start)
    end = pd.Timestamp(st.session_state.custom_end) + pd.Timedelta(days=1)
    return df[(df["Date"] >= start) & (df["Date"] < end)].copy()


def add_indicators(df):
    d = df.copy()
    c = d["Close"]
    d["MA20"] = c.rolling(20).mean()
    d["MA50"] = c.rolling(50).mean()
    std20 = c.rolling(20).std()
    d["BB_up"] = d["MA20"] + 2 * std20
    d["BB_low"] = d["MA20"] - 2 * std20

    delta = c.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    d["RSI"] = 100 - (100 / (1 + rs))
    d.loc[(avg_loss == 0) & (avg_gain > 0), "RSI"] = 100

    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    d["MACD"] = ema12 - ema26
    d["MACD_signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["MACD_hist"] = d["MACD"] - d["MACD_signal"]
    d["Daily Return %"] = c.pct_change() * 100
    return d

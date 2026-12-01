"""PDF report generation (ReportLab + Matplotlib charts)."""
import urllib.parse
from datetime import datetime
from io import BytesIO
from xml.sax.saxutils import escape as xml_escape

import numpy as np
import pandas as pd
import streamlit as st

from .config import DISCLAIMER_TEXT

try:  # PDF report generation
    from reportlab.lib.pagesizes import A4
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                    Image, PageBreak)
    REPORTLAB_OK = True
except Exception:  # pragma: no cover
    REPORTLAB_OK = False

try:  # charts inside the PDF report
    from matplotlib.figure import Figure
    import matplotlib.dates as mdates
    CHARTS_OK = True
except Exception:  # pragma: no cover
    CHARTS_OK = False

PDF_GREEN, PDF_RED, PDF_ORANGE, PDF_CYAN = "#00ff9d", "#ff4d4d", "#f39c12", "#00d4ff"
PDF_TXT, PDF_MUTED = "#ececec", "#9a9a9a"
_CH_BG, _CH_GRID = "#0d0d0d", "#2b2b2b"
PDF_W = 523  # usable page width in points


def pdf_text(value):
    """Make text safe for the built-in PDF font (no emojis / exotic symbols) and for Paragraph markup."""
    t = "" if value is None else str(value)
    for a, b in {"\u2019": "'", "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-",
                 "\u2014": "-", "\u2026": "...", "\u00a0": " "}.items():
        t = t.replace(a, b)
    t = t.encode("latin-1", "ignore").decode("latin-1")
    return xml_escape(t.strip())


def pdf_url(url):
    u = str(url or "").strip()
    return xml_escape(u, {'"': "&quot;"}) if u.lower().startswith(("http://", "https://")) else ""


def human_num(n):
    try:
        n = float(n)
    except (TypeError, ValueError):
        return "N/A"
    if np.isnan(n):
        return "N/A"
    for lim, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(n) >= lim:
            return f"{n / lim:.2f}{suf}"
    return f"{n:,.2f}"


def _num(v, fmt="{:.2f}", default="N/A"):
    try:
        v = float(v)
        return default if np.isnan(v) else fmt.format(v)
    except (TypeError, ValueError):
        return default


# ---------- charts (matplotlib, dark theme) ----------
def _new_fig(h):
    return Figure(figsize=(7.25, h), facecolor=_CH_BG, constrained_layout=True)


def _style_ax(ax, title=None):
    ax.set_facecolor(_CH_BG)
    for sp in ax.spines.values():
        sp.set_color(_CH_GRID)
    ax.tick_params(colors=PDF_MUTED, labelsize=7)
    ax.grid(True, color=_CH_GRID, linewidth=0.5, alpha=0.8)
    if title:
        ax.set_title(title, color=PDF_TXT, fontsize=9, loc="left", fontweight="bold")


def _date_axis(ax):
    loc = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.xaxis.get_offset_text().set_color(PDF_MUTED)


def _legend(ax, **kw):
    ax.legend(fontsize=7, facecolor=_CH_BG, edgecolor=_CH_GRID, labelcolor=PDF_TXT, **kw)


def _to_image(fig, h):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=170, facecolor=_CH_BG)
    buf.seek(0)
    return Image(buf, width=PDF_W, height=PDF_W * h / 7.25)


def chart_price(df):
    x = df["Date"].values
    vol_ok = "Volume" in df.columns and df["Volume"].fillna(0).sum() > 0
    h = 3.8 if vol_ok else 3.1
    fig = _new_fig(h)
    if vol_ok:
        ax, axv = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    else:
        ax, axv = fig.subplots(), None
    _style_ax(ax, "Price Trend  |  MA20, MA50 & Bollinger Bands")
    ax.fill_between(x, df["BB_low"], df["BB_up"], color="#9696ff", alpha=0.12, label="Bollinger Band")
    ax.plot(x, df["Close"], color=PDF_GREEN, lw=1.3, label="Close")
    ax.plot(x, df["MA20"], color=PDF_ORANGE, lw=0.9, label="MA 20")
    ax.plot(x, df["MA50"], color=PDF_CYAN, lw=0.9, label="MA 50")
    _legend(ax, loc="upper left", ncol=4)
    if axv is not None:
        _style_ax(axv)
        axv.bar(x, df["Volume"], color="#2e7d4f", width=1.0)
        axv.set_ylabel("Volume", color=PDF_MUTED, fontsize=7)
        _date_axis(axv)
    else:
        _date_axis(ax)
    return _to_image(fig, h)


def chart_rsi(df):
    x, h = df["Date"].values, 2.2
    fig = _new_fig(h)
    ax = fig.subplots()
    _style_ax(ax, "Relative Strength Index (RSI 14)")
    ax.plot(x, df["RSI"], color="#b388ff", lw=1.1)
    ax.axhline(70, color=PDF_RED, ls="--", lw=0.8)
    ax.axhline(30, color=PDF_GREEN, ls="--", lw=0.8)
    ax.fill_between(x, 70, df["RSI"].clip(lower=70), color=PDF_RED, alpha=0.25)
    ax.fill_between(x, 30, df["RSI"].clip(upper=30), color=PDF_GREEN, alpha=0.25)
    ax.set_ylim(0, 100)
    _date_axis(ax)
    return _to_image(fig, h)


def chart_macd(df):
    x, h = df["Date"].values, 2.3
    fig = _new_fig(h)
    ax = fig.subplots()
    _style_ax(ax, "MACD (12, 26, 9)")
    hist = df["MACD_hist"].fillna(0).values
    ax.bar(x, hist, color=np.where(hist >= 0, "#2e9e6b", "#c0392b"), width=1.0, label="Histogram")
    ax.plot(x, df["MACD"], color=PDF_GREEN, lw=1.0, label="MACD")
    ax.plot(x, df["MACD_signal"], color=PDF_ORANGE, lw=1.0, label="Signal")
    _legend(ax, loc="upper left", ncol=3)
    _date_axis(ax)
    return _to_image(fig, h)


def chart_returns(df):
    h = 2.3
    fig = _new_fig(h)
    ax = fig.subplots()
    _style_ax(ax, "Daily Returns Distribution (%)")
    rets = df["Daily Return %"].dropna()
    ax.hist(rets, bins=40, color=PDF_GREEN, alpha=0.8, edgecolor=_CH_BG)
    ax.axvline(0, color="white", lw=0.8)
    ax.axvline(float(rets.mean()), color=PDF_ORANGE, lw=1.0, ls="--", label=f"Mean {rets.mean():+.2f}%")
    _legend(ax, loc="upper right")
    return _to_image(fig, h)


def chart_news(counts, rows, mood):
    h = 3.0
    fig = _new_fig(h)
    axd, axb = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 2]})
    _style_ax(axd)
    axd.grid(False)
    axd.set_title("Market Mood", color=PDF_TXT, fontsize=9, loc="left", fontweight="bold")
    vals = [counts.get("Positive", 0), counts.get("Negative", 0), counts.get("Neutral", 0)]
    if sum(vals) > 0:
        axd.pie(vals, colors=[PDF_GREEN, PDF_RED, "#777777"], startangle=90, counterclock=False,
                wedgeprops=dict(width=0.38, edgecolor=_CH_BG),
                labels=[f"{n} {v}" if v else "" for n, v in zip(("Pos", "Neg", "Neu"), vals)],
                textprops=dict(color=PDF_TXT, fontsize=7))
        axd.text(0, 0, mood, ha="center", va="center", color=PDF_TXT, fontsize=9, fontweight="bold")
    for sp in axd.spines.values():
        sp.set_visible(False)
    axd.set_xticks([])
    axd.set_yticks([])

    top = rows[:8]
    _style_ax(axb, "Sentiment Score per Headline (-1 to +1)")
    ys = list(range(len(top)))
    scores = [r["Score"] for r in top]
    axb.barh(ys, scores, color=[PDF_GREEN if s > 0.05 else PDF_RED if s < -0.05 else "#777777" for s in scores])
    axb.set_yticks(ys)
    axb.set_yticklabels([pdf_text(r["Headline"])[:44] + ("..." if len(pdf_text(r["Headline"])) > 44 else "")
                         for r in top], fontsize=6.3, color=PDF_TXT)
    axb.invert_yaxis()
    axb.axvline(0, color="white", lw=0.8)
    axb.set_xlim(-1, 1)
    return _to_image(fig, h)


def chart_models(mdf):
    h = 2.7
    fig = _new_fig(h)
    ax1, ax2 = fig.subplots(1, 2)
    short = {"Random Forest Regressor": "Random Forest", "Linear Regression": "Linear Reg.",
             "Support Vector Regressor (SVR)": "SVR"}
    names = [short.get(n, str(n)[:14]) for n in mdf["Model"]]
    idx = np.arange(len(names))
    _style_ax(ax1, "Classification Quality (%)")
    for k, (col, colr) in enumerate((("Direction Acc %", PDF_GREEN), ("Precision %", PDF_CYAN),
                                     ("Recall %", PDF_ORANGE))):
        ax1.bar(idx + (k - 1) * 0.26, mdf[col].astype(float), width=0.26, color=colr, label=col.replace(" %", ""))
    ax1.axhline(50, color="white", ls="--", lw=0.7)
    ax1.set_xticks(idx)
    ax1.set_xticklabels(names, fontsize=7, color=PDF_TXT)
    ax1.set_ylim(0, 118)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    _legend(ax1, loc="upper right", ncol=3)
    _style_ax(ax2, "Prediction Error (lower is better)")
    ax2.bar(idx - 0.2, mdf["MAE"].astype(float), width=0.4, color=PDF_GREEN, label="MAE")
    ax2.bar(idx + 0.2, mdf["RMSE"].astype(float), width=0.4, color=PDF_RED, label="RMSE")
    ax2.set_xticks(idx)
    ax2.set_xticklabels(names, fontsize=7, color=PDF_TXT)
    ax2.set_ylim(0, max(float(mdf["MAE"].max()), float(mdf["RMSE"].max())) * 1.3)
    _legend(ax2, loc="upper right", ncol=2)
    return _to_image(fig, h)


def chart_pred(test_df):
    h = 3.0
    fig = _new_fig(h)
    ax = fig.subplots()
    _style_ax(ax, "Actual vs Predicted (unseen 20% test data)")
    x = test_df["Date"].values
    ax.plot(x, test_df["Close"], color="#cfcfcf", lw=1.2, label="Actual")
    ax.plot(x, test_df["Predicted"], color=PDF_GREEN, lw=1.1, ls="--", label="Model prediction")
    _legend(ax, loc="upper left", ncol=2)
    _date_axis(ax)
    return _to_image(fig, h)


def chart_forecast(hist_tail, fc, last_date, last_close, horizon):
    h = 3.1
    fig = _new_fig(h)
    ax = fig.subplots()
    _style_ax(ax, f"{horizon}-Day Forecast with ~90% Range")
    ax.plot(hist_tail["Date"].values, hist_tail["Close"], color="#cfcfcf", lw=1.2, label="Actual (recent)")
    ax.fill_between(fc["Date"].values, fc["Lower"], fc["Upper"], color=PDF_ORANGE, alpha=0.18, label="~90% range")
    fx = np.concatenate([np.array([np.datetime64(pd.Timestamp(last_date))]), fc["Date"].values])
    fy = np.concatenate([[last_close], fc["Forecast"].values])
    ax.plot(fx, fy, color=PDF_ORANGE, lw=1.4, marker="o", ms=3, label="Forecast")
    ax.annotate(f"{fy[-1]:,.2f}", (fx[-1], fy[-1]), textcoords="offset points", xytext=(-6, 8),
                color=PDF_ORANGE, fontsize=8, fontweight="bold", ha="right")
    _legend(ax, loc="upper left", ncol=3)
    _date_axis(ax)
    return _to_image(fig, h)


# ---------- PDF builder ----------
def build_pdf_report(ctx):
    """Multi-page black-theme PDF: overview, technicals, news sentiment, ML benchmark, forecast & verdict.
    Interactive parts: clickable navigation bar, PDF bookmarks panel, back-to-top links,
    clickable news headlines and a clickable Yahoo Finance ticker link."""
    if not REPORTLAB_OK:
        raise RuntimeError("reportlab is not installed")

    K = colors.black
    C_PANEL, C_ROW_A, C_ROW_B = colors.HexColor("#121212"), colors.HexColor("#101010"), colors.HexColor("#171717")
    C_HEAD, C_LINE = colors.HexColor("#1e2124"), colors.HexColor("#2b2b2b")
    W, H = A4

    def cell(text, color=PDF_TXT, size=8.3, bold=False, align=0, leading=None):
        stl = ParagraphStyle("c", fontName="Helvetica-Bold" if bold else "Helvetica", fontSize=size,
                             leading=leading or size + 2.6, textColor=colors.HexColor(color), alignment=align)
        return Paragraph(text, stl)

    def dark_table(data, widths, header=True):
        t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
        style = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("GRID", (0, 0), (-1, -1), 0.4, C_LINE),
                 ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                 ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5)]
        for r in range(len(data)):
            bg = C_HEAD if (header and r == 0) else (C_ROW_A if r % 2 else C_ROW_B)
            style.append(("BACKGROUND", (0, r), (-1, r), bg))
        t.setStyle(TableStyle(style))
        return t

    def heading(text, key):
        t = Table([[cell(text, PDF_GREEN, 15, True, leading=18),
                    cell('<a href="#sec_overview" color="#9a9a9a">^ Back to top</a>', PDF_MUTED, 8, align=2)]],
                  colWidths=[PDF_W - 90, 90])
        t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, 0), 1.2, colors.HexColor(PDF_GREEN)),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 5), ("LEFTPADDING", (0, 0), (-1, -1), 0),
                               ("RIGHTPADDING", (0, 0), (-1, -1), 0), ("VALIGN", (0, 0), (-1, -1), "BOTTOM")]))
        t._bm_key, t._bm_title = key, text.replace("&amp;", "&")
        return t

    def card(label, value, color=PDF_TXT, sub="", subcolor=PDF_MUTED):
        sub_html = f'<br/><font size="7.5" color="{subcolor}">{sub}</font>' if sub else ""
        return Paragraph(f'<font size="7.5" color="{PDF_MUTED}">{label}</font><br/>'
                         f'<font size="14" color="{color}"><b>{value}</b></font>{sub_html}',
                         ParagraphStyle("card", fontName="Helvetica", fontSize=10, leading=17))

    def card_row(cards):
        t = Table([cards], colWidths=[PDF_W / len(cards)] * len(cards))
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), C_PANEL), ("INNERGRID", (0, 0), (-1, -1), 3, K),
                               ("BOX", (0, 0), (-1, -1), 3, K), ("TOPPADDING", (0, 0), (-1, -1), 7),
                               ("BOTTOMPADDING", (0, 0), (-1, -1), 7), ("LEFTPADDING", (0, 0), (-1, -1), 9),
                               ("VALIGN", (0, 0), (-1, -1), "TOP")]))
        return t

    def add_chart(story, fn, *args):
        if not CHARTS_OK:
            return
        try:
            story.append(fn(*args))
            story.append(Spacer(1, 6))
        except Exception:
            pass

    # ---------- numbers ----------
    px_df = ctx["price_df"]
    c = px_df["Close"]
    last = float(c.iloc[-1])
    day_chg = (last / float(c.iloc[-2]) - 1) * 100 if len(c) > 1 else 0.0
    period_ret = (last / float(c.iloc[0]) - 1) * 100
    vol = float(c.pct_change().std() * np.sqrt(252) * 100)
    rets = px_df["Daily Return %"].dropna()
    cur = pdf_text(ctx.get("currency", ""))
    mood = ctx["mood"]
    rsi_now = px_df["RSI"].iloc[-1]
    ma20, ma50 = px_df["MA20"].iloc[-1], px_df["MA50"].iloc[-1]
    macd, macd_sig = px_df["MACD"].iloc[-1], px_df["MACD_signal"].iloc[-1]
    bb_up, bb_low = px_df["BB_up"].iloc[-1], px_df["BB_low"].iloc[-1]
    green_or_red = lambda v: PDF_GREEN if v >= 0 else PDF_RED
    mood_col = {"Positive": PDF_GREEN, "Negative": PDF_RED}.get(mood, PDF_TXT)
    avg_vol = px_df["Volume"].mean() if "Volume" in px_df.columns else np.nan
    is_csv = ctx.get("is_csv", False)

    story = []

    # ================= PAGE 1: OVERVIEW =================
    title = cell("STOCKSENSE", PDF_GREEN, 36, True, leading=40)
    title._bm_key, title._bm_title = "sec_overview", "Overview"
    story += [title,
              cell(f"Stock Trend Analysis &amp; Forecast Report  |  <b>{pdf_text(ctx['ticker'])}</b>"
                   + (f" - {pdf_text(ctx['name'])}" if ctx.get("name") and ctx["name"] != ctx["ticker"] else ""),
                   PDF_TXT, 11, leading=15),
              cell(f"Generated {datetime.now().strftime('%d %b %Y, %H:%M')}", PDF_MUTED, 8.5), Spacer(1, 8)]

    nav_items = [("Overview", "sec_overview"), ("Technicals", "sec_tech"), ("News Sentiment", "sec_news"),
                 ("ML Benchmark", "sec_ml"), ("Forecast &amp; Verdict", "sec_fc")]
    nav = Table([[cell(f'<a href="#{k}" color="{PDF_GREEN}">{n}</a>', PDF_GREEN, 9, True, align=1)
                  for n, k in nav_items]], colWidths=[PDF_W / 5] * 5)
    nav.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), C_HEAD), ("INNERGRID", (0, 0), (-1, -1), 0.6, K),
                             ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor(PDF_GREEN)),
                             ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story += [nav, Spacer(1, 4), cell("Tip: click a section above, use the bookmarks panel, or click any headline link.",
                                      PDF_MUTED, 7.5, align=1), Spacer(1, 8)]

    vcol = ctx["verdict_color"]
    vbox = Table([[cell("COMBINED MARKET VERDICT", PDF_MUTED, 8.5, align=1)],
                  [cell(f"<b>{pdf_text(ctx['verdict'])}</b>", vcol, 24, align=1, leading=28)],
                  [cell(f"Model view: <b>{pdf_text(ctx['model_dir'])}</b> ({ctx['change_pct']:+.2f}% over {ctx['horizon']} "
                        f"days)  |  News mood: <b>{pdf_text(mood)}</b>  |  Model: {pdf_text(ctx['selected_model'])}",
                        PDF_TXT, 8.8, align=1)]], colWidths=[PDF_W])
    vbox.setStyle(TableStyle([("BOX", (0, 0), (-1, -1), 1.8, colors.HexColor(vcol)),
                              ("BACKGROUND", (0, 0), (-1, -1), C_PANEL), ("TOPPADDING", (0, 0), (-1, -1), 4),
                              ("BOTTOMPADDING", (0, 0), (-1, -1), 5)]))
    story += [vbox, Spacer(1, 7)]

    story.append(card_row([
        card("LAST CLOSE", f"{last:,.2f} {cur}".strip(), PDF_TXT, f"{day_chg:+.2f}% today", green_or_red(day_chg)),
        card("PERIOD RETURN", f"{period_ret:+.2f}%", green_or_red(period_ret), pdf_text(ctx["period"])),
        card("VOLATILITY (ANN.)", _num(vol, "{:.1f}%"), PDF_ORANGE, "std of daily returns"),
        card("MARKET CAP", human_num(ctx.get("market_cap")), PDF_TXT)]))
    story.append(card_row([
        card("PERIOD HIGH / LOW", f"{c.max():,.1f} / {c.min():,.1f}", PDF_TXT),
        card("AVG DAILY VOLUME", human_num(avg_vol), PDF_TXT),
        card("RSI (14)", _num(rsi_now, "{:.1f}"),
             PDF_RED if rsi_now > 70 else PDF_GREEN if rsi_now < 30 else PDF_TXT,
             "overbought" if rsi_now > 70 else "oversold" if rsi_now < 30 else "neutral zone"),
        card("NEWS MOOD", pdf_text(mood), mood_col, "live headline NLP")]))
    story.append(Spacer(1, 8))

    ticker_html = pdf_text(ctx["ticker"])
    if not is_csv:
        ticker_html = (f'<a href="https://finance.yahoo.com/quote/{urllib.parse.quote(str(ctx["ticker"]))}" '
                       f'color="{PDF_CYAN}">{pdf_text(ctx["ticker"])}</a> (open on Yahoo Finance)')
    kv = [[cell("Ticker", PDF_MUTED, bold=True), cell(ticker_html), cell("Data Source", PDF_MUTED, bold=True),
           cell(pdf_text(ctx.get("price_source_text") or ("Uploaded CSV" if is_csv else "Yahoo Finance")))],
          [cell("Name", PDF_MUTED, bold=True), cell(pdf_text(ctx.get("name") or ctx["ticker"])),
           cell("Currency", PDF_MUTED, bold=True), cell(cur or "N/A")],
          [cell("Period", PDF_MUTED, bold=True), cell(pdf_text(ctx["period"])),
           cell("Rows", PDF_MUTED, bold=True), cell(f"{len(px_df):,}")],
          [cell("Date Range", PDF_MUTED, bold=True), cell(pdf_text(ctx["range"])),
           cell("Market Cap", PDF_MUTED, bold=True),
           cell(f"{ctx['market_cap']:,.0f}" if isinstance(ctx.get("market_cap"), (int, float)) else "N/A")]]
    story += [dark_table(kv, [70, 190, 80, 183], header=False), Spacer(1, 8)]
    add_chart(story, chart_price, px_df)

    # ================= PAGE 2: TECHNICALS =================
    story += [PageBreak(), heading("Technical Analysis", "sec_tech"), Spacer(1, 6)]
    tech_rows = [[cell(h_, PDF_GREEN, bold=True) for h_ in ("Indicator", "Current Value", "Reading")]]
    rsi_read = ("Overbought (>70)", PDF_RED) if rsi_now > 70 else ("Oversold (<30)", PDF_GREEN) if rsi_now < 30 \
        else ("Neutral zone", PDF_TXT)
    tech_rows.append([cell("RSI (14)"), cell(_num(rsi_now, "{:.1f}")), cell(*rsi_read)])
    if not np.isnan(ma50):
        tech_rows.append([cell("MA20 vs MA50"), cell(f"{ma20:,.2f} / {ma50:,.2f}"),
                          cell(*(("Bullish (MA20 above MA50)", PDF_GREEN) if ma20 > ma50
                                 else ("Bearish (MA20 below MA50)", PDF_RED)))])
        tech_rows.append([cell("Price vs MA50"), cell(f"{last:,.2f} vs {ma50:,.2f}"),
                          cell(*(("Uptrend (price above MA50)", PDF_GREEN) if last > ma50
                                 else ("Downtrend (price below MA50)", PDF_RED)))])
    tech_rows.append([cell("MACD vs Signal"), cell(f"{_num(macd, '{:.3f}')} / {_num(macd_sig, '{:.3f}')}"),
                      cell(*(("Bullish (MACD above signal)", PDF_GREEN) if macd > macd_sig
                             else ("Bearish (MACD below signal)", PDF_RED)))])
    if not np.isnan(bb_up) and bb_up != bb_low:
        pct_b = (last - bb_low) / (bb_up - bb_low) * 100
        tech_rows.append([cell("Bollinger %B"), cell(f"{pct_b:.0f}%"),
                          cell(*(("Near upper band", PDF_ORANGE) if pct_b > 80 else
                                 ("Near lower band", PDF_ORANGE) if pct_b < 20 else ("Mid-range", PDF_TXT)))])
    tech_rows.append([cell("Up days / Best / Worst day"),
                      cell(f"{(rets > 0).mean() * 100:.0f}% / {rets.max():+.2f}% / {rets.min():+.2f}%"),
                      cell("Daily return profile of the selected period")])
    story += [dark_table(tech_rows, [140, 160, 223]), Spacer(1, 8)]
    add_chart(story, chart_rsi, px_df)
    add_chart(story, chart_macd, px_df)
    add_chart(story, chart_returns, px_df)

    # ================= PAGE 3: NEWS =================
    story += [PageBreak(), heading("Live News Sentiment (NLP)", "sec_news"), Spacer(1, 6)]
    news = ctx.get("news")
    if not news or not news.get("rows"):
        story.append(cell(f"Overall mood: <b>{pdf_text(mood)}</b> - no live news was analysed for this dataset "
                          "(news sentiment is only available for Yahoo Finance tickers).", PDF_TXT, 9))
    else:
        cn = news["counts"]
        story += [cell(f"Overall mood: <b>{pdf_text(mood)}</b>  |  Positive: {cn['Positive']}  |  Negative: "
                       f"{cn['Negative']}  |  Neutral: {cn['Neutral']}  |  Average score: {news['avg']:+.2f}",
                       PDF_TXT, 9.5), Spacer(1, 6)]
        add_chart(story, chart_news, cn, news["rows"], mood)
        rows_ = [[cell(h_, PDF_GREEN, bold=True) for h_ in ("Sentiment", "Score", "Headline (click to open)", "Source")]]
        for r in news["rows"][:10]:
            head = pdf_text(r["Headline"])
            head = head if len(head) <= 115 else head[:112] + "..."
            url = pdf_url(r.get("Link"))
            head_html = f'<a href="{url}" color="{PDF_CYAN}">{head}</a>' if url else head
            col = {"Positive": PDF_GREEN, "Negative": PDF_RED}.get(r["Sentiment"], PDF_MUTED)
            rows_.append([cell(r["Sentiment"], col, 8, True), cell(f"{r['Score']:+.2f}", col, 8),
                          cell(head_html, PDF_TXT, 7.8, leading=9.5), cell(pdf_text(r.get("Publisher", "")), PDF_MUTED, 7.5)])
        story.append(dark_table(rows_, [52, 36, 340, 95]))
        if news.get("sources"):
            srows = [[cell(h_, PDF_GREEN, bold=True) for h_ in ("News Source", "Headlines", "Avg Score", "Mood")]]
            for s_ in news["sources"]:
                sc = s_["Avg Score"]
                col = {"Positive": PDF_GREEN, "Negative": PDF_RED}.get(s_["Mood"], PDF_MUTED)
                srows.append([cell(pdf_text(s_["Source"])), cell(str(s_["Headlines"])),
                              cell("-" if sc is None or sc != sc else f"{sc:+.2f}", col),
                              cell(pdf_text(s_["Mood"]), col, bold=True)])
            story += [Spacer(1, 8), cell("<b>Per-source breakdown</b> - each source has equal weight in the final mood",
                                         PDF_TXT, 8.5), Spacer(1, 3), dark_table(srows, [170, 90, 100, 163])]
            for fl in news.get("flags", []):
                story += [Spacer(1, 3), cell("Note: " + pdf_text(fl), PDF_ORANGE, 7.8)]
        story += [Spacer(1, 4), cell("Scores come from VADER with a finance-specific lexicon (words like surge, plunge, "
                                     "beats, downgrade). Above +0.05 = Positive, below -0.05 = Negative.", PDF_MUTED, 7.5)]

    # ================= PAGE 4: ML BENCHMARK =================
    story += [PageBreak(), heading("ML Model Benchmark", "sec_ml"), Spacer(1, 6)]
    mdf = ctx["models"]
    head_cols = ["Model", "Accuracy %", "MAE", "RMSE", "R2", "Direction %", "Precision %", "Recall %"]
    src_cols = ["Model", "Accuracy % (100-MAPE)", "MAE", "RMSE", "R²", "Direction Acc %", "Precision %", "Recall %"]
    data = [[cell(h_, PDF_GREEN, 8, True) for h_ in head_cols]]
    for _, row in mdf.iterrows():
        sel_ = row["Model"] == ctx["selected_model"]
        name = pdf_text(row["Model"]) + (" *" if sel_ else "")
        data.append([cell(name, PDF_GREEN if sel_ else PDF_TXT, 8, sel_)] +
                    [cell(str(row[k]), PDF_GREEN if sel_ else PDF_TXT, 8, sel_) for k in src_cols[1:]])
    story += [dark_table(data, [140, 56, 48, 48, 40, 60, 66, 65]),
              Spacer(1, 3), cell("* model used for the final forecast. Accuracy = 100 - MAPE. Direction = % of days the "
                                 "up/down move was predicted correctly (50% is a coin flip).", PDF_MUTED, 7.5),
              Spacer(1, 8)]
    add_chart(story, chart_models, mdf)
    n_tr, n_te = ctx["train_info"]
    story += [cell(f"<b>Training setup:</b> chronological 80% train ({n_tr:,} rows) / 20% test ({n_te:,} rows). "
                   "Features use only previous-day data: 1/2/3-day returns, 5-day momentum, price vs MA5 and MA20, "
                   "10-day volatility. Target: next-day return.", PDF_TXT, 8.3), Spacer(1, 8)]
    add_chart(story, chart_pred, ctx["test_df"])

    # ================= PAGE 5: FORECAST & VERDICT =================
    story += [PageBreak(), heading("Forecast &amp; Final Verdict", "sec_fc"), Spacer(1, 6)]
    fc = ctx["fc"]
    story += [vbox, Spacer(1, 8)]
    add_chart(story, chart_forecast, ctx["hist_tail"], fc, ctx["last_date"], ctx["last_close"], ctx["horizon"])
    frows = [[cell(h_, PDF_GREEN, 8, True, align=1) for h_ in
              ("Day", "Date", "Forecast", "Lower (~90%)", "Upper (~90%)", "vs Last Close")]]
    for i, r in enumerate(fc.itertuples(index=False), start=1):
        chg = (r.Forecast / ctx["last_close"] - 1) * 100
        frows.append([cell(str(i), PDF_MUTED, 8, align=1), cell(pd.Timestamp(r.Date).strftime("%d %b %Y"), PDF_TXT, 8, align=1),
                      cell(f"{r.Forecast:,.2f}", PDF_TXT, 8, True, align=1), cell(f"{r.Lower:,.2f}", PDF_MUTED, 8, align=1),
                      cell(f"{r.Upper:,.2f}", PDF_MUTED, 8, align=1),
                      cell(f"{chg:+.2f}%", green_or_red(chg), 8, True, align=1)])
    story += [dark_table(frows, [40, 95, 95, 95, 95, 103]), Spacer(1, 6),
              cell("The forecast is produced recursively (each predicted day feeds the next), so uncertainty widens "
                   "with the horizon. The ~90% range is based on the model's error on unseen test data.", PDF_MUTED, 7.5),
              Spacer(1, 10), cell("<b>Disclaimer:</b> " + DISCLAIMER_TEXT, PDF_MUTED, 7.8)]

    # ---------- build ----------
    class _Doc(SimpleDocTemplate):
        def afterFlowable(self, fl):
            key = getattr(fl, "_bm_key", None)
            if key:
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(getattr(fl, "_bm_title", key), key, 0, 0)

    def on_page(canv, doc_):
        canv.saveState()
        canv.setFillColor(K)
        canv.rect(0, 0, W, H, stroke=0, fill=1)
        canv.setFillColor(colors.HexColor(PDF_GREEN))
        canv.rect(0, H - 6, W, 6, stroke=0, fill=1)
        canv.setFillColor(colors.HexColor(PDF_MUTED))
        canv.setFont("Helvetica", 7.5)
        canv.drawString(36, 16, "STOCKSENSE  |  Educational purposes only - not financial advice")
        canv.drawRightString(W - 36, 16, f"Page {doc_.page}")
        canv.restoreState()

    def on_first(canv, doc_):
        on_page(canv, doc_)
        canv.showOutline()

    buf = BytesIO()
    doc = _Doc(buf, pagesize=A4, leftMargin=36, rightMargin=36, topMargin=30, bottomMargin=32,
               title=f"STOCKSENSE Report - {ctx['ticker']}", author="STOCKSENSE")
    doc.build(story, onFirstPage=on_first, onLaterPages=on_page)
    return buf.getvalue()


@st.cache_data(show_spinner="Building PDF report...", max_entries=6)
def cached_pdf_report(ctx):
    return build_pdf_report(ctx)

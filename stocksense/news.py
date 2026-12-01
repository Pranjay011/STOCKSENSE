"""Live news fetching from multiple sources + NLP sentiment (VADER with finance lexicon)."""
import re
import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import streamlit as st
import yfinance as yf
from textblob import TextBlob

try:  # VADER + finance lexicon (much better than plain TextBlob on stock headlines)
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
except Exception:  # pragma: no cover
    SentimentIntensityAnalyzer = None


FINANCE_LEXICON = {
    # positive
    "surge": 2.6, "surges": 2.6, "surged": 2.6, "surging": 2.6, "soar": 2.8, "soars": 2.8, "soared": 2.8,
    "jump": 2.0, "jumps": 2.0, "jumped": 2.0, "rally": 2.3, "rallies": 2.3, "rallied": 2.3,
    "gain": 1.8, "gains": 1.8, "gained": 1.8, "rise": 1.5, "rises": 1.5, "rose": 1.5, "climb": 1.6,
    "climbs": 1.6, "beat": 2.0, "beats": 2.0, "record": 1.6, "high": 0.8, "highs": 1.2, "hits": 0.0,
    "upgrade": 2.3, "upgrades": 2.3, "upgraded": 2.3, "outperform": 2.3, "bullish": 2.6, "strong": 1.8,
    "growth": 1.6, "profit": 1.6, "profits": 1.6, "profitable": 1.8, "buyback": 1.5, "dividend": 1.2,
    "raises": 1.4, "boost": 1.8, "boosts": 1.8, "breakthrough": 2.0, "expands": 1.3, "partnership": 1.2,
    "approval": 1.6, "approved": 1.6, "optimism": 1.8, "recovery": 1.6, "rebound": 1.8, "rebounds": 1.8,
    "outpace": 1.6, "top": 1.0, "tops": 1.6, "milestone": 1.5, "demand": 0.8, "wins": 1.8, "win": 1.6,
    # negative
    "plunge": -3.0, "plunges": -3.0, "plunged": -3.0, "plummet": -3.0, "plummets": -3.0, "tumble": -2.6,
    "tumbles": -2.6, "tumbled": -2.6, "slump": -2.6, "slumps": -2.6, "fall": -1.8, "falls": -1.8,
    "fell": -1.8, "drop": -1.8, "drops": -1.8, "dropped": -1.8, "decline": -1.8, "declines": -1.8,
    "declined": -1.8, "slide": -1.8, "slides": -1.8, "sink": -2.0, "sinks": -2.0, "miss": -2.0,
    "misses": -2.0, "missed": -2.0, "downgrade": -2.3, "downgrades": -2.3, "downgraded": -2.3,
    "cut": -1.5, "cuts": -1.5, "layoff": -2.3, "layoffs": -2.3, "lawsuit": -2.2, "sued": -2.2,
    "probe": -2.0, "investigation": -2.0, "fraud": -3.5, "loss": -2.0, "losses": -2.0, "bearish": -2.6,
    "weak": -1.8, "weakness": -1.8, "recall": -2.0, "recalls": -2.0, "concern": -1.5, "concerns": -1.5,
    "warning": -2.0, "warns": -2.0, "selloff": -2.5, "sell-off": -2.5, "crash": -3.0, "crashes": -3.0,
    "bankruptcy": -3.5, "risk": -1.2, "risks": -1.2, "fear": -2.0, "fears": -2.0, "slash": -2.0,
    "slashes": -2.0, "lower": -1.0, "underperform": -2.3, "volatile": -1.2, "fine": 0.0, "fined": -2.0,
    "penalty": -2.0, "ban": -1.8, "banned": -1.8, "scandal": -3.0, "halt": -1.8, "delay": -1.5,
    "delays": -1.5, "struggle": -1.8, "struggles": -1.8, "shortfall": -2.0, "tariff": -1.0, "tariffs": -1.0,
}
_VADER = None
if SentimentIntensityAnalyzer is not None:
    try:
        _VADER = SentimentIntensityAnalyzer()
        _VADER.lexicon.update(FINANCE_LEXICON)
    except Exception:
        _VADER = None


def headline_polarity(text):
    """Sentiment score in [-1, 1]. VADER + finance lexicon; TextBlob only as fallback."""
    if _VADER is not None:
        return float(_VADER.polarity_scores(text)["compound"])
    return float(TextBlob(text).sentiment.polarity)


NEWS_SOURCES = ["Yahoo Finance", "Google News", "Bing News", "GDELT"]


def _http_get(url, timeout=10):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def news_query(ticker, name=None):
    base = ticker.split(".")[0].replace("-USD", "")
    word = "crypto" if ticker.upper().endswith("-USD") else "stock"
    if name and name != ticker:
        short = re.sub(r"\b(inc|corp|corporation|co|ltd|limited|plc|holdings|group|company|llc|ag|sa|nv)\b\.?,?",
                       "", name, flags=re.I)
        short = " ".join(re.sub(r"[^A-Za-z0-9 &]", " ", short).split())
        if short:
            return f"{short} {word}"
    return f"{base} {word}"


def _parse_yahoo_rss(data, limit):
    root = ET.fromstring(data)
    items = []
    for it in root.findall(".//item")[:limit]:
        title = (it.findtext("title") or "").strip()
        if title:
            items.append({"title": title, "link": (it.findtext("link") or "").strip(),
                          "publisher": "Yahoo Finance", "source": "Yahoo Finance"})
    return items


def _parse_google_rss(data, limit):
    root = ET.fromstring(data)
    items = []
    for it in root.findall(".//item")[:limit]:
        title = (it.findtext("title") or "").strip()
        src = (it.findtext("source") or "Google News").strip()
        if title.endswith(" - " + src):
            title = title[: -len(src) - 3].strip()
        if title:
            items.append({"title": title, "link": (it.findtext("link") or "").strip(),
                          "publisher": src, "source": "Google News"})
    return items


def _parse_bing_rss(data, limit):
    root = ET.fromstring(data)
    items = []
    for it in root.findall(".//item")[:limit]:
        title = (it.findtext("title") or "").strip()
        link = (it.findtext("link") or "").strip()
        real = urllib.parse.parse_qs(urllib.parse.urlparse(link).query).get("url", [link])[0]
        pub = "Bing News"
        for child in it:
            if child.tag.split("}")[-1] == "Source" and (child.text or "").strip():
                pub = child.text.strip()
        if title:
            items.append({"title": title, "link": real, "publisher": pub, "source": "Bing News"})
    return items


def _parse_gdelt(data, limit):
    arts = (json.loads(data).get("articles") or [])[:limit]
    items = []
    for a in arts:
        title = (a.get("title") or "").strip()
        if title:
            items.append({"title": title, "link": a.get("url") or "",
                          "publisher": a.get("domain") or "GDELT", "source": "GDELT"})
    return items


def _news_yahoo(ticker, limit):
    items = []
    try:
        url = ("https://feeds.finance.yahoo.com/rss/2.0/headline?s="
               f"{urllib.parse.quote(ticker)}&region=US&lang=en-US")
        items = _parse_yahoo_rss(_http_get(url), limit)
    except Exception:
        pass
    if not items:  # yfinance news (still Yahoo, same source slot)
        try:
            for n in (yf.Ticker(ticker).news or [])[:limit]:
                c = n.get("content") or n
                title = (c.get("title") or "").strip()
                canon = c.get("canonicalUrl")
                link = canon.get("url") if isinstance(canon, dict) else (c.get("link") or "")
                prov = c.get("provider")
                pub = prov.get("displayName") if isinstance(prov, dict) else (c.get("publisher") or "Yahoo Finance")
                if title:
                    items.append({"title": title, "link": link or "", "publisher": pub, "source": "Yahoo Finance"})
        except Exception:
            pass
    return items


def _news_google(query, limit):
    try:
        url = f"https://news.google.com/rss/search?q={urllib.parse.quote(query)}&hl=en-US&gl=US&ceid=US:en"
        return _parse_google_rss(_http_get(url), limit)
    except Exception:
        return []


def _news_bing(query, limit):
    try:
        return _parse_bing_rss(_http_get(f"https://www.bing.com/news/search?q={urllib.parse.quote(query)}&format=rss"), limit)
    except Exception:
        return []


def _news_gdelt(query, limit):
    try:
        url = ("https://api.gdeltproject.org/api/v2/doc/doc?query="
               f"{urllib.parse.quote(query + ' sourcelang:english')}"
               f"&mode=ArtList&maxrecords={limit}&format=json&sort=DateDesc&timespan=7d")
        return _parse_gdelt(_http_get(url, timeout=12), limit)
    except Exception:
        return []


@st.cache_data(ttl=600, show_spinner=False)
def _fetch_news_cached(ticker, name, limit):
    """Pull headlines from several INDEPENDENT sources in parallel."""
    q = news_query(ticker, name)
    jobs = [("Yahoo Finance", lambda: _news_yahoo(ticker, limit)), ("Google News", lambda: _news_google(q, limit)),
            ("Bing News", lambda: _news_bing(q, limit)), ("GDELT", lambda: _news_gdelt(q, limit))]
    out = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [(n, ex.submit(fn)) for n, fn in jobs]
        for _, f in futs:
            try:
                out.extend(f.result(timeout=25))
            except Exception:
                pass
    if not out:
        raise RuntimeError("no news")  # raising keeps empty results out of the cache
    return out


def fetch_news(ticker, name=None, limit=8):
    try:
        return _fetch_news_cached(ticker, name, limit)
    except Exception:
        return []


def mood_from_score(avg):
    return "Positive" if avg > 0.05 else "Negative" if avg < -0.05 else "Neutral"


def analyze_sentiment(items):
    """Dedupe, interleave sources, score each headline. With 2+ sources the mood is the average of
    per-source averages (every source has equal weight), so no single source can dominate."""
    seen, uniq = set(), []
    for n in items:
        key = re.sub(r"[^a-z0-9 ]", "", n["title"].lower())[:70]
        if key and key not in seen:
            seen.add(key)
            uniq.append(n)
    by_src = {}
    for n in uniq:
        by_src.setdefault(n.get("source", "News"), []).append(n)
    ordered, i = [], 0
    while any(i < len(v) for v in by_src.values()):
        for v in by_src.values():
            if i < len(v):
                ordered.append(v[i])
        i += 1

    counts = {"Positive": 0, "Negative": 0, "Neutral": 0}
    rows, scores, per_src = [], [], {}
    for n in ordered:
        pol = headline_polarity(n["title"])
        scores.append(pol)
        per_src.setdefault(n.get("source", "News"), []).append(pol)
        if pol > 0.05:
            tag, icon, css = "Positive", "🟢", "positive"
        elif pol < -0.05:
            tag, icon, css = "Negative", "🔴", "negative"
        else:
            tag, icon, css = "Neutral", "⚪", ""
        counts[tag] += 1
        rows.append({"Headline": n["title"], "Publisher": n["publisher"], "Source": n.get("source", "News"),
                     "Link": n["link"], "Sentiment": tag, "Icon": icon, "Class": css, "Score": pol})

    if len(per_src) >= 2:
        avg = float(np.mean([np.mean(v) for v in per_src.values()]))
        mood = mood_from_score(avg)
    else:
        avg = float(np.mean(scores)) if scores else 0.0
        if counts["Positive"] > counts["Negative"]:
            mood = "Positive"
        elif counts["Negative"] > counts["Positive"]:
            mood = "Negative"
        else:
            mood = mood_from_score(avg)
    return rows, counts, mood, avg


def summarize_sources(rows):
    g = {}
    for r in rows:
        g.setdefault(r.get("Source", "News"), []).append(r["Score"])
    out = []
    for src in NEWS_SOURCES + [k for k in g if k not in NEWS_SOURCES]:
        sc = g.get(src, [])
        if sc:
            avg = float(np.mean(sc))
            out.append({"Source": src, "Headlines": len(sc), "Avg Score": round(avg, 3),
                        "Mood": mood_from_score(avg), "Status": "OK"})
        elif src in NEWS_SOURCES:
            out.append({"Source": src, "Headlines": 0, "Avg Score": np.nan, "Mood": "-", "Status": "No data"})
    return out


def source_bias_flags(summary):
    live = [x for x in summary if x["Headlines"] > 0]
    flags = []
    if len(live) == 1:
        flags.append(f"Only one news source responded ({live[0]['Source']}), so this mood relies on a single source.")
    for x in live:
        others = [o["Avg Score"] for o in live if o is not x and o["Headlines"] >= 2]
        if x["Headlines"] >= 2 and others:
            gap = x["Avg Score"] - float(np.mean(others))
            if abs(gap) > 0.30:
                flags.append(f"{x['Source']} is noticeably {'more positive' if gap > 0 else 'more negative'} than the "
                             f"other sources ({gap:+.2f}). Possible source bias - the verdict uses the source-balanced "
                             "average, so no single source can dominate.")
    return flags

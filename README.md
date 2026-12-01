# 📈 STOCKSENSE

A Streamlit web app that walks you through a stock-analysis workflow in four steps: **load data → explore it with live news sentiment → train machine-learning models → get a forecast and a downloadable report.**

> ⚠️ **Disclaimer:** STOCKSENSE is built for educational and project purposes only. It does **not** provide financial advice. Do your own research or consult a financial advisor before making any investment decision.

---

## ✨ Features

**Step 1 – Data Source**
- Fetch live price history from **Yahoo Finance** (`yfinance`), or upload your own **CSV** dataset
- Optional **Alpha Vantage** cross-check: compares recent closing prices against a second, independent source
- Automatic fallback to Alpha Vantage if Yahoo returns nothing
- Time-period presets (1 Month, 6 Months, 1 Year, 5 Years, Max) or a custom date range

**Step 2 – EDA & News**
- Interactive charts (Plotly): price line, candlestick, technical indicators, statistics
- Live headlines pulled in parallel from multiple sources (Yahoo, Google News, Bing News, GDELT)
- NLP sentiment scoring with VADER (finance lexicon), with TextBlob as fallback
- A "Data Sources & Verification" tab showing where the data came from and how well sources agree

**Step 3 – Model Training**
- Choose one model or **compare all three**:
  - Random Forest Regressor
  - Linear Regression
  - Support Vector Regressor (SVR)
- Features use only past data (no look-ahead leakage); target is the next day's return
- Evaluation with R², precision and recall

**Step 4 – Prediction & Dashboard**
- Multi-day forecast, combined with news mood into a final verdict
- Export results as **CSV** (for BI / visualization tools)
- Download a **PDF summary report** (ReportLab + Matplotlib charts)

**Portfolio (👤 icon, top right)**
- Add holdings (ticker, shares, buy price), edit them, refresh live prices
- Saved locally to `portfolio.csv` (git-ignored, never uploaded)

---

## 🗂️ Project Structure

```
stocksense-project/
├── app.py                      # Streamlit entry point
├── requirements.txt
├── .gitignore
├── .streamlit/
│   └── secrets.toml.example    # template for your API key
└── stocksense/
    ├── config.py               # constants, model names, features
    ├── data.py                 # Yahoo / Alpha Vantage / CSV loading, indicators
    ├── models.py               # feature engineering, training, forecasting
    ├── news.py                 # news fetching + sentiment
    ├── portfolio.py            # portfolio storage and live prices
    ├── report.py               # PDF report generation
    ├── state.py                # session state and callbacks
    ├── styles.py               # custom CSS
    └── views/                  # one file per UI step / page
```

---

## 🚀 Getting Started

### 1. Clone the repo
```bash
git clone https://github.com/<your-username>/<your-repo>.git
cd <your-repo>
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the app
```bash
streamlit run app.py
```
The app opens at `http://localhost:8501`.

---

## 🔑 Alpha Vantage API Key (optional)

The app works without a key using Yahoo Finance alone. A key adds price cross-checking and a backup data source.

1. Get a free key: <https://www.alphavantage.co/support/#api-key> (free tier: 25 requests/day)
2. Provide it in **any one** of these ways:

| Method | How |
|---|---|
| Sidebar | Paste it into the "Alpha Vantage API Key" box (kept in memory only) |
| Secrets file | Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and replace `YOUR_KEY_HERE` |
| Environment variable | Set `ALPHAVANTAGE_API_KEY` |

> 🔒 `.streamlit/secrets.toml` and `.env` are listed in `.gitignore`, so your key is never committed. **Never paste a real key into the code or the `.example` file.**

---

## 🛠️ Tech Stack

Python · Streamlit · pandas · NumPy · scikit-learn · Plotly · yfinance · VADER · TextBlob · ReportLab · Matplotlib

---

## 📝 Notes

- Alpha Vantage cross-check supports stocks and ETFs only (not indices, crypto or futures).
- Indian tickers use Yahoo's `.NS` / `.BO` suffix (e.g. `RELIANCE.NS`); the cross-check maps them to BSE.
- Datasets need at least 100 rows to train the models.
- Predictions are statistical estimates from historical data and should not be treated as certain.

---

## 📄 License

Add a license of your choice (e.g. MIT) before publishing, or remove this section.

"""Constants shared across the app."""

PERIOD_OPTIONS = ["1 Month", "6 Months", "1 Year", "5 Years", "Max Range", "Custom Date Range"]
PERIOD_DAYS = {"1 Month": 30, "6 Months": 182, "1 Year": 365, "5 Years": 1826}
MODEL_NAMES = ["Random Forest Regressor", "Linear Regression", "Support Vector Regressor (SVR)"]
COMPARE_ALL = "Compare All 3 Models"
FEATURES = ["R1", "R2", "R3", "R5", "MA5R", "MA20R", "Vol10"]
MIN_ROWS = 100
STEP_LABELS = ["Data Source", "EDA & News", "Model Training", "Prediction"]
PORTFOLIO_FILE = "portfolio.csv"
PORTFOLIO_COLS = ["Ticker", "Shares", "Buy Price"]

DISCLAIMER_TEXT = ("STOCKSENSE is designed for educational and project purposes only. It does not provide "
                   "financial advice. Please conduct your own research or consult a financial advisor before "
                   "making any investment decisions.")

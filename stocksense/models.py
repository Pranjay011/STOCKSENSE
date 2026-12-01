"""Machine learning: feature engineering, training/evaluation, forecasting, final verdict."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, precision_score, recall_score

from .config import FEATURES


def make_model(name):
    if name == "Random Forest Regressor":
        return RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=5,
                                     random_state=42, n_jobs=-1)
    if name == "Linear Regression":
        return LinearRegression()
    return SVR(kernel="rbf", C=1.0, epsilon=0.1)


def build_feature_frame(dates, close):
    """Features use ONLY data up to previous day (no leakage). Target = today's return."""
    s = pd.Series(np.asarray(close, dtype=float))
    s1 = s.shift(1)
    out = pd.DataFrame({
        "Date": pd.to_datetime(np.asarray(dates)),
        "Close": s,
        "Base": s1,
        "R1": s1 / s.shift(2) - 1,
        "R2": s.shift(2) / s.shift(3) - 1,
        "R3": s.shift(3) / s.shift(4) - 1,
        "R5": s1 / s.shift(6) - 1,
        "MA5R": s1 / s1.rolling(5).mean() - 1,
        "MA20R": s1 / s1.rolling(20).mean() - 1,
        "Vol10": s1.pct_change().rolling(10).std(),
        "Target": s / s1 - 1,
    })
    return out.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)


def next_features(h):
    """Same features as build_feature_frame, for the next (unseen) day."""
    h = np.asarray(h, dtype=float)
    rets = np.diff(h[-11:]) / h[-11:-1]
    return {
        "R1": h[-1] / h[-2] - 1, "R2": h[-2] / h[-3] - 1, "R3": h[-3] / h[-4] - 1,
        "R5": h[-1] / h[-6] - 1, "MA5R": h[-1] / h[-5:].mean() - 1,
        "MA20R": h[-1] / h[-20:].mean() - 1, "Vol10": rets.std(ddof=1),
    }


def train_and_evaluate(dates, close, model_name, test_size=0.2):
    data = build_feature_frame(dates, close)
    if len(data) < 60:
        raise ValueError("Training ke liye data kam hai. Bada time period chuno.")

    split = int(len(data) * (1 - test_size))
    split = min(max(split, 30), len(data) - 10)
    train, test = data.iloc[:split], data.iloc[split:].copy()

    scaler = StandardScaler().fit(train[FEATURES])
    y_scale = float(train["Target"].std()) or 1e-6
    model = make_model(model_name)
    model.fit(scaler.transform(train[FEATURES]), train["Target"].values / y_scale)

    pred_ret = model.predict(scaler.transform(test[FEATURES])) * y_scale
    test["PredRet"] = pred_ret
    test["Predicted"] = test["Base"] * (1 + pred_ret)

    actual, pred = test["Close"].values, test["Predicted"].values
    mae = float(np.mean(np.abs(actual - pred)))
    rmse = float(np.sqrt(np.mean((actual - pred) ** 2)))
    mape = float(np.mean(np.abs(actual - pred) / actual) * 100)
    r2 = float(r2_score(actual, pred))
    dir_actual = (test["Target"].values > 0).astype(int)
    dir_pred = (pred_ret > 0).astype(int)
    naive_mae = float(np.mean(np.abs(test["Close"].values - test["Base"].values)))
    metrics = {
        "mae": mae, "rmse": rmse, "mape": mape, "r2": r2,
        "accuracy": max(0.0, 100 - mape),
        "dir_acc": float(np.mean(dir_actual == dir_pred) * 100),
        "precision": float(precision_score(dir_actual, dir_pred, zero_division=0) * 100),
        "recall": float(recall_score(dir_actual, dir_pred, zero_division=0) * 100),
        "naive_mae": naive_mae, "beats_naive": mae < naive_mae,
        "n_train": len(train), "n_test": len(test),
    }

    # Final model refit on ALL data (used for future forecast)
    scaler_f = StandardScaler().fit(data[FEATURES])
    y_scale_f = float(data["Target"].std()) or 1e-6
    model_f = make_model(model_name)
    model_f.fit(scaler_f.transform(data[FEATURES]), data["Target"].values / y_scale_f)

    return {
        "model_name": model_name, "metrics": metrics, "test_df": test,
        "data": data[["Date", "Close"]], "model": model_f, "scaler": scaler_f,
        "y_scale": y_scale_f, "sigma": float(np.std(test["Target"].values - pred_ret)),
        "history": np.asarray(close, dtype=float), "last_date": pd.Timestamp(np.asarray(dates)[-1]),
    }


def forecast_future(res, horizon, freq="B"):
    hist = list(res["history"])
    dates = pd.date_range(res["last_date"] + pd.Timedelta(days=1), periods=horizon, freq=freq)
    rows = []
    for k, d in enumerate(dates, start=1):
        feats = pd.DataFrame([next_features(hist)], columns=FEATURES)
        pr = float(res["model"].predict(res["scaler"].transform(feats))[0] * res["y_scale"])
        pr = float(np.clip(pr, -0.10, 0.10))
        price = hist[-1] * (1 + pr)
        hist.append(price)
        band = 1.645 * res["sigma"] * np.sqrt(k)
        rows.append({"Date": d, "Forecast": price,
                     "Lower": max(price * (1 - band), 0.0), "Upper": price * (1 + band)})
    return pd.DataFrame(rows)


def combine_verdict(model_dir, mood):
    if model_dir == "Flat":
        return "SIDEWAYS ↔️", "#a0a0a0"
    if model_dir == "Bullish":
        if mood == "Positive":
            return "STRONG UPTREND 🚀", "#00ff9d"
        if mood == "Negative":
            return "VOLATILE / UNCERTAIN ⚖️", "#f39c12"
        return "UPTREND 📈", "#00ff9d"
    if mood == "Negative":
        return "STRONG DOWNTREND 💥", "#ff4d4d"
    if mood == "Positive":
        return "VOLATILE / UNCERTAIN ⚖️", "#f39c12"
    return "DOWNTREND 📉", "#ff4d4d"


def results_table(results):
    rows = []
    for name, r in results.items():
        m = r["metrics"]
        rows.append({
            "Model": name, "Accuracy % (100-MAPE)": round(m["accuracy"], 2),
            "MAE": round(m["mae"], 4), "RMSE": round(m["rmse"], 4), "R²": round(m["r2"], 3),
            "Direction Acc %": round(m["dir_acc"], 1), "Precision %": round(m["precision"], 1),
            "Recall %": round(m["recall"], 1),
        })
    return pd.DataFrame(rows)

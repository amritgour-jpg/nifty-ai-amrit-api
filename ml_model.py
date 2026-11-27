
import yfinance as yf
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def train_nifty_model():

    # Download historical NIFTY data
    data = yf.download(
        "^NSEI",
        period="2y",
        interval="1d",
        auto_adjust=True,
        progress=False
    )

    if data.empty:
        raise ValueError("Unable to download NIFTY historical data.")

    # Handle Yahoo Finance column formats
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data[["Open", "High", "Low", "Close", "Volume"]].copy()

    # Technical indicators
    data["Return"] = data["Close"].pct_change()
    data["EMA20"] = data["Close"].ewm(span=20).mean()
    data["EMA50"] = data["Close"].ewm(span=50).mean()
    data["RSI"] = calculate_rsi(data["Close"])
    data["Volatility"] = data["Return"].rolling(10).std()

    # Target: will next day's closing price be higher?
    data["Target"] = (
        data["Close"].shift(-1) > data["Close"]
    ).astype(int)

    features = [
        "Return",
        "EMA20",
        "EMA50",
        "RSI",
        "Volatility"
    ]

    data = data.dropna()

    # Remove the final row because tomorrow's result is unknown
    data = data.iloc[:-1]

    X = data[features]
    y = data["Target"]

    if len(data) < 100:
        raise ValueError("Not enough historical data to train the model.")

    # Chronological split: do not shuffle financial time-series data
    split = int(len(data) * 0.8)

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]
    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=5,
        min_samples_leaf=5,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    # Predict direction using the latest available data
    latest = data[features].iloc[[-1]]
    probabilities = model.predict_proba(latest)[0]

    classes = list(model.classes_)
    up_probability = probabilities[classes.index(1)]

    if up_probability >= 0.60:
        signal = "BULLISH"
    elif up_probability <= 0.40:
        signal = "BEARISH"
    else:
        signal = "NEUTRAL"

    return {
        "signal": signal,
        "up_probability": up_probability * 100,
        "test_accuracy": accuracy * 100,
        "training_rows": len(X_train),
        "testing_rows": len(X_test)
    }


def calculate_rsi(close, period=14):
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    return 100 - (100 / (1 + rs))

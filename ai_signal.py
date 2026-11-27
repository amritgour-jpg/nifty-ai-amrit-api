
import yfinance as yf
import pandas as pd
from ta.trend import EMAIndicator, MACD
from ta.momentum import RSIIndicator

def analyze_nifty():

    data = yf.download(
        "^NSEI",
        period="5d",
        interval="5m",
        progress=False
    )

    if data.empty:
        return {"signal": "NO DATA"}

    # Handle Yahoo Finance multi-level columns
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    close = data["Close"]

    data["EMA20"] = EMAIndicator(
        close=close, window=20
    ).ema_indicator()

    data["EMA50"] = EMAIndicator(
        close=close, window=50
    ).ema_indicator()

    data["RSI"] = RSIIndicator(
        close=close, window=14
    ).rsi()

    macd = MACD(close=close)

    data["MACD"] = macd.macd()
    data["MACD_SIGNAL"] = macd.macd_signal()

    latest = data.iloc[-1]

    bullish = (
        latest["EMA20"] > latest["EMA50"]
        and latest["RSI"] > 55
        and latest["MACD"] > latest["MACD_SIGNAL"]
    )

    bearish = (
        latest["EMA20"] < latest["EMA50"]
        and latest["RSI"] < 45
        and latest["MACD"] < latest["MACD_SIGNAL"]
    )

    if bullish:
        signal = "BULLISH - WATCH FOR CE"
    elif bearish:
        signal = "BEARISH - WATCH FOR PE"
    else:
        signal = "NO TRADE"

    return {
        "price": round(float(latest["Close"]), 2),
        "ema20": round(float(latest["EMA20"]), 2),
        "ema50": round(float(latest["EMA50"]), 2),
        "rsi": round(float(latest["RSI"]), 2),
        "signal": signal
    }


if __name__ == "__main__":
    result = analyze_nifty()

    print("\n===== AI NIFTY ANALYSIS =====")

    for key, value in result.items():
        print(f"{key.upper()}: {value}")

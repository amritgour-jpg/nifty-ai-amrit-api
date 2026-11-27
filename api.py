
from fastapi import FastAPI
import yfinance as yf
import pandas as pd
import ta

app = FastAPI(title="NIFTY AI AMRIT API")

@app.get("/")
def home():
    return {"message": "NIFTY AI AMRIT API is running"}

@app.get("/analysis")
def analysis():
    try:
        data = yf.download(
            "^NSEI",
            period="5d",
            interval="5m",
            progress=False
        )

        if data.empty or len(data) < 50:
            return {"status": "NO DATA", "signal": "NO TRADE"}

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        close = data["Close"].dropna()

        if len(close) < 50:
            return {"status": "INSUFFICIENT DATA", "signal": "NO TRADE"}

        ema20 = ta.trend.ema_indicator(close, window=20).iloc[-1]
        ema50 = ta.trend.ema_indicator(close, window=50).iloc[-1]
        rsi = ta.momentum.rsi(close, window=14).iloc[-1]
        price = close.iloc[-1]

        signal = "NO TRADE"

        if price > ema20 > ema50 and rsi > 55:
            signal = "BULLISH - WATCH FOR CE"
        elif price < ema20 < ema50 and rsi < 45:
            signal = "BEARISH - WATCH FOR PE"

        return {
            "status": "OK",
            "price": round(float(price), 2),
            "ema20": round(float(ema20), 2),
            "ema50": round(float(ema50), 2),
            "rsi": round(float(rsi), 2),
            "signal": signal,
            "data_source": "Yahoo Finance"
        }

    except Exception as e:
        return {
            "status": "ERROR",
            "signal": "NO TRADE",
            "message": str(e)
        }

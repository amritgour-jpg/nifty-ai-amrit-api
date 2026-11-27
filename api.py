
from fastapi import FastAPI
import yfinance as yf
import pandas as pd
import ta
from datetime import datetime, timezone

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

        if data.empty:
            return {
                "status": "NO DATA",
                "signal": "NO TRADE"
            }

        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        required = ["Close", "High", "Low"]
        if not all(col in data.columns for col in required):
            return {
                "status": "INVALID DATA",
                "signal": "NO TRADE"
            }

        data = data.dropna(subset=required)

        if len(data) < 50:
            return {
                "status": "INSUFFICIENT DATA",
                "signal": "NO TRADE"
            }

        close = data["Close"]
        high = data["High"]
        low = data["Low"]

        ema20 = ta.trend.ema_indicator(
            close, window=20
        ).iloc[-1]

        ema50 = ta.trend.ema_indicator(
            close, window=50
        ).iloc[-1]

        rsi = ta.momentum.rsi(
            close, window=14
        ).iloc[-1]

        atr = ta.volatility.average_true_range(
            high, low, close, window=14
        ).iloc[-1]

        price = float(close.iloc[-1])
        atr = float(atr)

        signal = "NO TRADE"
        entry = None
        stop_loss = None
        target = None
        risk_reward = None

        if price > ema20 > ema50 and rsi > 55:
            signal = "BULLISH - WATCH FOR CE"

            entry = price
            stop_loss = price - atr
            target = price + (atr * 1.5)
            risk_reward = 1.5

        elif price < ema20 < ema50 and rsi < 45:
            signal = "BEARISH - WATCH FOR PE"

            entry = price
            stop_loss = price + atr
            target = price - (atr * 1.5)
            risk_reward = 1.5

        return {
            "status": "OK",
            "price": round(price, 2),
            "ema20": round(float(ema20), 2),
            "ema50": round(float(ema50), 2),
            "rsi": round(float(rsi), 2),
            "atr": round(atr, 2),
            "signal": signal,
            "entry": round(entry, 2) if entry is not None else None,
            "stop_loss": round(stop_loss, 2) if stop_loss is not None else None,
            "target": round(target, 2) if target is not None else None,
            "risk_reward": risk_reward,
            "trade_status": "WAITING" if entry is not None else "NO TRADE",
            "data_source": "Yahoo Finance",
            "updated_at": datetime.now(timezone.utc).isoformat()
        }

    except Exception as e:
        return {
            "status": "ERROR",
            "signal": "NO TRADE",
            "message": str(e)
        }


from fastapi import FastAPI
import yfinance as yf
import pandas as pd
import ta
from datetime import datetime, timezone
import math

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

        data = data[required].apply(
            pd.to_numeric, errors="coerce"
        ).dropna()

        if len(data) < 50:
            return {
                "status": "INSUFFICIENT DATA",
                "signal": "NO TRADE"
            }

        close = data["Close"]
        high = data["High"]
        low = data["Low"]

        # Technical indicators
        ema20 = float(
            ta.trend.ema_indicator(close, window=20).iloc[-1]
        )

        ema50 = float(
            ta.trend.ema_indicator(close, window=50).iloc[-1]
        )

        rsi = float(
            ta.momentum.rsi(close, window=14).iloc[-1]
        )

        atr = float(
            ta.volatility.average_true_range(
                high, low, close, window=14
            ).iloc[-1]
        )

        price = float(close.iloc[-1])

        if not all(math.isfinite(x) for x in [price, ema20, ema50, rsi, atr]) or atr <= 0:
            raise ValueError("Invalid technical indicator values")

        # Support and Resistance from previous candles
        history = data.iloc[:-1]

        recent20 = history.tail(20)
        recent50 = history.tail(50)

        support1 = float(recent20["Low"].min())
        support2 = float(recent50["Low"].min())

        resistance1 = float(recent20["High"].max())
        resistance2 = float(recent50["High"].max())

        # Pivot Point from previous candle
        previous = data.iloc[-2]

        pivot = float(
            (previous["High"] + previous["Low"] + previous["Close"]) / 3
        )

        # Breakout / Breakdown
        if price > resistance1:
            market_status = "BREAKOUT"
        elif price < support1:
            market_status = "BREAKDOWN"
        else:
            market_status = "RANGE"

        # CALL levels
        call_stop_loss = price - atr
        call_target1 = price + atr
        call_target2 = price + (atr * 1.5)
        call_target3 = price + (atr * 2)

        # PUT levels
        put_stop_loss = price + atr
        put_target1 = price - atr
        put_target2 = price - (atr * 1.5)
        put_target3 = price - (atr * 2)

        # Existing AI signal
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
            "ema20": round(ema20, 2),
            "ema50": round(ema50, 2),
            "rsi": round(rsi, 2),
            "atr": round(atr, 2),

            "signal": signal,
            "entry": round(entry, 2) if entry is not None else None,
            "stop_loss": round(stop_loss, 2) if stop_loss is not None else None,
            "target": round(target, 2) if target is not None else None,
            "risk_reward": risk_reward,
            "trade_status": "WAITING" if entry is not None else "NO TRADE",

            # Support and Resistance
            "support1": round(support1, 2),
            "support2": round(support2, 2),
            "resistance1": round(resistance1, 2),
            "resistance2": round(resistance2, 2),
            "pivot": round(pivot, 2),

            # Market status
            "market_status": market_status,

            # CALL levels
            "call_stop_loss": round(call_stop_loss, 2),
            "call_target1": round(call_target1, 2),
            "call_target2": round(call_target2, 2),
            "call_target3": round(call_target3, 2),

            # PUT levels
            "put_stop_loss": round(put_stop_loss, 2),
            "put_target1": round(put_target1, 2),
            "put_target2": round(put_target2, 2),
            "put_target3": round(put_target3, 2),

            "data_source": "Yahoo Finance",
            "updated_at": datetime.now(timezone.utc).isoformat()
        }

    except Exception as e:
        return {
            "status": "ERROR",
            "signal": "NO TRADE",
            "message": str(e)
        }

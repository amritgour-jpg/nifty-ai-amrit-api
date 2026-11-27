
import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go

from ml_model import train_nifty_model
from ta.momentum import RSIIndicator
from ta.trend import EMAIndicator, MACD

st.set_page_config(
    page_title="NIFTY AI Trader(By Amrit GPT)",
    page_icon="📈",
    layout="wide"
)

# -------------------------
# ACCOUNT
# -------------------------
if "capital" not in st.session_state:
    st.session_state.capital = 25000.0

st.title("📈 NIFTY AI TRADER(By Amrit GPT)")
st.caption("NIFTY 50 | Intraday | Options Buying | Paper Trading")

st.metric("Virtual Capital", f"₹{st.session_state.capital:,.2f}")

# -------------------------
# MARKET DATA
# -------------------------
st.sidebar.header("Market Settings")

timeframe = st.sidebar.selectbox(
    "Timeframe",
    ["5m", "15m", "1d"]
)

period = "6mo" if timeframe == "1d" else "5d"

@st.cache_data(ttl=60)
def get_data(interval, period):
    df = yf.Ticker("^NSEI").history(
        period=period,
        interval=interval,
        auto_adjust=False
    )

    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    return df.dropna(subset=["Open", "High", "Low", "Close"])

if st.sidebar.button("Refresh Market Data"):
    get_data.clear()

try:
    with st.spinner("Loading NIFTY market data..."):
        df = get_data(timeframe, period)

except Exception as e:
    st.error(f"Market data error: {e}")
    st.stop()

if df.empty:
    st.error("No market data available. Try refreshing later.")
    st.stop()

if len(df) < 50:
    st.warning("Not enough candles for reliable indicator calculations.")
    st.stop()

# -------------------------
# INDICATORS
# -------------------------
df["EMA20"] = EMAIndicator(
    close=df["Close"], window=20
).ema_indicator()

df["EMA50"] = EMAIndicator(
    close=df["Close"], window=50
).ema_indicator()

df["RSI"] = RSIIndicator(
    close=df["Close"], window=14
).rsi()

macd_indicator = MACD(
    close=df["Close"],
    window_fast=12,
    window_slow=26,
    window_sign=9
)

df["MACD"] = macd_indicator.macd()
df["MACD_SIGNAL"] = macd_indicator.macd_signal()

# -------------------------
# VWAP
# -------------------------
typical_price = (
    df["High"] + df["Low"] + df["Close"]
) / 3

volume = df["Volume"].fillna(0)

if timeframe in ["5m", "15m"]:
    # Reset VWAP for each trading day
    dates = pd.Series(df.index.date, index=df.index)

    pv = typical_price * volume

    cumulative_pv = pv.groupby(dates).cumsum()
    cumulative_volume = volume.groupby(dates).cumsum()

    df["VWAP"] = (
        cumulative_pv /
        cumulative_volume.replace(0, np.nan)
    )
else:
    # Rolling 20-session VWAP proxy for daily candles
    pv = typical_price * volume

    df["VWAP"] = (
        pv.rolling(20).sum() /
        volume.rolling(20).sum().replace(0, np.nan)
    )

# -------------------------
# VOLUME ANALYSIS
# -------------------------
df["VOLUME_AVG"] = volume.rolling(20).mean()

latest = df.iloc[-1]

price = float(latest["Close"])
rsi = float(latest["RSI"])
ema20 = float(latest["EMA20"])
ema50 = float(latest["EMA50"])
macd = float(latest["MACD"])
macd_signal = float(latest["MACD_SIGNAL"])
vwap = float(latest["VWAP"])

volume_confirmed = (
    pd.notna(latest["VOLUME_AVG"])
    and latest["Volume"] > latest["VOLUME_AVG"]
)

# -------------------------
# SIGNAL SCORING
# -------------------------
bullish_checks = {
    "Price above EMA20": price > ema20,
    "EMA20 above EMA50": ema20 > ema50,
    "MACD bullish": macd > macd_signal,
    "Price above VWAP": price > vwap,
    "RSI bullish": 50 < rsi < 70,
    "Volume confirmation": volume_confirmed
}

bearish_checks = {
    "Price below EMA20": price < ema20,
    "EMA20 below EMA50": ema20 < ema50,
    "MACD bearish": macd < macd_signal,
    "Price below VWAP": price < vwap,
    "RSI bearish": 30 < rsi < 50,
    "Volume confirmation": volume_confirmed
}

bull_score = sum(bullish_checks.values())
bear_score = sum(bearish_checks.values())

# Require agreement from at least five indicators
if bull_score >= 5:
    signal = "BUY CALL"
    confidence = bull_score / 6 * 100

elif bear_score >= 5:
    signal = "BUY PUT"
    confidence = bear_score / 6 * 100

else:
    signal = "NO TRADE"
    confidence = max(bull_score, bear_score) / 6 * 100


# ==========================================
# COMBINE TECHNICAL ANALYSIS + ML PREDICTION
# ==========================================

# Preserve the original technical signal
technical_signal = signal

# Store ML result between Streamlit reruns
if "ml_result" not in st.session_state:
    st.session_state.ml_result = None

if "ml_result_time" not in st.session_state:
    st.session_state.ml_result_time = None

ml_result = st.session_state.ml_result

if ml_result is None:
    ml_signal = "NOT RUN"
    combined_signal = "NO TRADE"

else:
    ml_signal = ml_result.get("signal", "NEUTRAL")

    if (
        technical_signal == "BUY CALL"
        and ml_signal == "BULLISH"
    ):
        combined_signal = "BUY CALL"

    elif (
        technical_signal == "BUY PUT"
        and ml_signal == "BEARISH"
    ):
        combined_signal = "BUY PUT"

    else:
        combined_signal = "NO TRADE"

# Use combined signal for the existing paper-trading controls
signal = combined_signal

# -------------------------
# MARKET DASHBOARD
# -------------------------
st.divider()
st.subheader("NIFTY 50 Market Analysis")

c1, c2, c3, c4 = st.columns(4)

c1.metric("NIFTY Price", f"{price:,.2f}")
c2.metric("RSI", f"{rsi:.2f}")
c3.metric("EMA 20", f"{ema20:,.2f}")
c4.metric("EMA 50", f"{ema50:,.2f}")

# ==========================================
# COMBINED AI DECISION DISPLAY
# ==========================================

st.subheader("Combined ML + Technical Decision")

d1, d2, d3 = st.columns(3)

d1.metric("Technical Signal", technical_signal)
d2.metric("Daily ML Signal", ml_signal)
d3.metric("Combined Signal", combined_signal)

if ml_result is not None:

    m1, m2 = st.columns(2)

    m1.metric(
        "Model-estimated upward probability",
        f'{ml_result["up_probability"]:.2f}%'
    )

    m2.metric(
        "Historical test accuracy",
        f'{ml_result["test_accuracy"]:.2f}%'
    )

    st.caption(
        "ML result generated: "
        + str(st.session_state.ml_result_time)
    )

else:
    st.warning(
        "Run the ML prediction at the bottom of the dashboard "
        "before considering a combined signal."
    )

st.info(
    "A trade signal is produced only when technical analysis "
    "and the daily ML direction agree."
)

# -------------------------
# AI SIGNAL
# -------------------------
st.subheader("AI Signal Engine")

c1, c2, c3 = st.columns(3)

c1.metric("Bullish Score", f"{bull_score}/6")
c2.metric("Bearish Score", f"{bear_score}/6")
c3.metric("Indicator Agreement", f"{confidence:.0f}%")

if signal == "BUY CALL":
    st.success("🟢 BUY CALL - Bullish conditions detected")

elif signal == "BUY PUT":
    st.error("🔴 BUY PUT - Bearish conditions detected")

else:
    st.warning("🟡 NO TRADE - Wait for stronger confirmation")

st.caption(
    "Indicator agreement is not a statistically validated "
    "probability of a profitable trade."
)

# -------------------------
# INDICATOR CHECKLIST
# -------------------------
st.subheader("Bullish Indicator Checklist")

for name, passed in bullish_checks.items():
    if passed:
        st.success("✓ " + name)
    else:
        st.write("○ " + name)

st.subheader("Bearish Indicator Checklist")

for name, passed in bearish_checks.items():
    if passed:
        st.error("✓ " + name)
    else:
        st.write("○ " + name)

# -------------------------
# CANDLESTICK CHART
# -------------------------
st.subheader("NIFTY 50 Price Chart")

fig = go.Figure()

fig.add_trace(go.Candlestick(
    x=df.index,
    open=df["Open"],
    high=df["High"],
    low=df["Low"],
    close=df["Close"],
    name="NIFTY"
))

for column in ["EMA20", "EMA50", "VWAP"]:
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df[column],
        name=column
    ))

fig.update_layout(
    height=500,
    template="plotly_dark",
    xaxis_rangeslider_visible=False
)

st.plotly_chart(fig, width="stretch")

# -------------------------
# RSI CHART
# -------------------------
st.subheader("RSI Analysis")

rsi_fig = go.Figure()

rsi_fig.add_trace(go.Scatter(
    x=df.index,
    y=df["RSI"],
    name="RSI"
))

rsi_fig.add_hline(y=70, line_dash="dash")
rsi_fig.add_hline(y=30, line_dash="dash")
rsi_fig.add_hline(y=50, line_dash="dot")

rsi_fig.update_layout(
    height=280,
    template="plotly_dark",
    yaxis=dict(range=[0, 100])
)

st.plotly_chart(rsi_fig, width="stretch")

# -------------------------
# MACD CHART
# -------------------------
st.subheader("MACD Analysis")

macd_fig = go.Figure()

macd_fig.add_trace(go.Scatter(
    x=df.index,
    y=df["MACD"],
    name="MACD"
))

macd_fig.add_trace(go.Scatter(
    x=df.index,
    y=df["MACD_SIGNAL"],
    name="Signal Line"
))

macd_fig.update_layout(
    height=280,
    template="plotly_dark"
)

st.plotly_chart(macd_fig, width="stretch")

# -------------------------
# DATA STATUS
# -------------------------
st.divider()

st.subheader("Market Data Status")

st.write("Selected timeframe:", timeframe)
st.write("Candles received:", len(df))
st.write("Latest candle:", str(df.index[-1]))
st.write("Data source: Yahoo Finance")
st.caption(
    "Data may be delayed, incomplete or unavailable. "
    "Signals are experimental and paper trading only."
)

st.info(
    "Options contract selection, premium analysis, "
    "stop-loss simulation and trade journal will be added "
    "in the next development stages."
)


# ==========================================================
# STEP 4: NIFTY OPTIONS ANALYSIS & PAPER TRADING
# ==========================================================

st.divider()
st.title("🎯 NIFTY Options Paper Trading")

# -------------------------
# INITIALIZE PAPER ACCOUNT
# -------------------------

if "open_positions" not in st.session_state:
    st.session_state.open_positions = []

if "closed_trades" not in st.session_state:
    st.session_state.closed_trades = []

if "next_trade_id" not in st.session_state:
    st.session_state.next_trade_id = 1

# -------------------------
# TRADING RISK SETTINGS
# -------------------------

st.subheader("1. Trading Risk Management")

r1, r2, r3 = st.columns(3)

with r1:
    lot_size = st.number_input(
        "NIFTY lot size",
        min_value=1,
        value=65,
        step=1,
        help="Verify the current contract lot size with NSE or your broker."
    )

with r2:
    risk_percent = st.number_input(
        "Maximum risk per trade (%)",
        min_value=0.5,
        max_value=5.0,
        value=2.0,
        step=0.5
    )

with r3:
    daily_loss_percent = st.number_input(
        "Daily loss limit (%)",
        min_value=0.5,
        max_value=10.0,
        value=2.0,
        step=0.5
    )

stop_percent = st.slider(
    "Option premium stop-loss (%)",
    min_value=5,
    max_value=40,
    value=10
)

target_percent = st.slider(
    "Option premium target (%)",
    min_value=10,
    max_value=100,
    value=20
)

capital = st.session_state.capital

max_risk = capital * risk_percent / 100
daily_loss_limit = capital * daily_loss_percent / 100

today = pd.Timestamp.now().date()

today_pnl = sum(
    trade["P&L"]
    for trade in st.session_state.closed_trades
    if pd.Timestamp(trade["Exit Time"]).date() == today
)

st.write(f"Maximum risk per trade: ₹{max_risk:,.2f}")
st.write(f"Daily loss limit: ₹{daily_loss_limit:,.2f}")
st.write(f"Today's realized P&L: ₹{today_pnl:,.2f}")

# -------------------------
# OPTION CHAIN DATA
# -------------------------

# -------------------------
# STEP 5: DUAL OPTION-CHAIN ENGINE
# -------------------------

# Calculate NIFTY ATM strike
atm_strike = int(round(price / 50) * 50)

st.subheader("2. NIFTY Option Chain - Dual Data Mode")

# Initialize simulated data storage
if "sim_option_chain" not in st.session_state:
    st.session_state.sim_option_chain = None

if "sim_last_spot" not in st.session_state:
    st.session_state.sim_last_spot = None

if "sim_update_time" not in st.session_state:
    st.session_state.sim_update_time = None


# Select data source
data_source = st.radio(
    "Select option-chain data source",
    [
        "Simulated premiums",
        "CSV option-chain upload"
    ],
    horizontal=True
)


# -------------------------
# MODE 1: SIMULATED OPTIONS
# -------------------------

if data_source == "Simulated premiums":

    st.warning(
        "SIMULATION MODE: These are artificial option premiums. "
        "They are not live NSE prices or executable market quotes."
    )

    # Generate strike prices around ATM
    strikes = np.arange(
        atm_strike - 200,
        atm_strike + 251,
        50
    )

    previous_chain = st.session_state.sim_option_chain

    previous_spot = st.session_state.sim_last_spot

    spot_change = (
        price - previous_spot
        if previous_spot is not None
        else 0.0
    )

    # Initialize premiums on first run
    if previous_chain is None:

        option_data = []

        for strike in strikes:

            distance = abs(price - strike)

            time_value = (
                35 * np.exp(-distance / 250) + 5
            )

            ce_intrinsic = max(price - strike, 0)

            pe_intrinsic = max(strike - price, 0)

            option_data.append({
                "Strike": float(strike),
                "CE_LTP": round(ce_intrinsic + time_value, 2),
                "PE_LTP": round(pe_intrinsic + time_value, 2)
            })

        st.session_state.sim_option_chain = pd.DataFrame(
            option_data
        )

        st.session_state.sim_last_spot = price

        st.session_state.sim_update_time = pd.Timestamp.now()

    # Manually simulate the next premium movement
    if st.button(
        "🔄 Simulate Next Premium Update",
        width="stretch"
    ):

        old_chain = st.session_state.sim_option_chain

        old_prices = old_chain.set_index("Strike")

        rng = np.random.default_rng()

        updated_data = []

        for strike in strikes:

            distance = abs(price - strike)

            time_value = (
                35 * np.exp(-distance / 250) + 5
            )

            ce_intrinsic = max(price - strike, 0)

            pe_intrinsic = max(strike - price, 0)

            call_delta = 1 / (
                1 + np.exp(-(price - strike) / 80)
            )

            put_delta = call_delta - 1

            if strike in old_prices.index:

                old_ce = float(
                    old_prices.loc[strike, "CE_LTP"]
                )

                old_pe = float(
                    old_prices.loc[strike, "PE_LTP"]
                )

                new_ce = (
                    old_ce
                    + call_delta * spot_change
                    + rng.normal(0, 1.5)
                )

                new_pe = (
                    old_pe
                    + put_delta * spot_change
                    + rng.normal(0, 1.5)
                )

            else:

                new_ce = ce_intrinsic + time_value

                new_pe = pe_intrinsic + time_value

            updated_data.append({
                "Strike": float(strike),
                "CE_LTP": round(max(0.05, new_ce), 2),
                "PE_LTP": round(max(0.05, new_pe), 2)
            })

        st.session_state.sim_option_chain = pd.DataFrame(
            updated_data
        )

        st.session_state.sim_last_spot = price

        st.session_state.sim_update_time = pd.Timestamp.now()

        st.rerun()

    option_chain = st.session_state.sim_option_chain.copy()

    st.caption(
        "Last simulated update: "
        + str(st.session_state.sim_update_time)
    )

    st.info(
        "Use the update button to generate another simulated "
        "premium movement. This is not a real-time feed."
    )


# -------------------------
# MODE 2: CSV OPTION CHAIN
# -------------------------

else:

    st.info(
        "Upload a CSV exported from an option-chain data provider."
    )

    sample_csv = pd.DataFrame({
        "Strike": [25000, 25050, 25100],
        "CE_LTP": [120.0, 95.0, 75.0],
        "PE_LTP": [65.0, 85.0, 110.0],
        "CE_OI": [10000, 12000, 15000],
        "PE_OI": [15000, 12000, 10000],
        "CE_VOLUME": [500, 700, 900],
        "PE_VOLUME": [800, 600, 400]
    })

    st.download_button(
        "Download CSV Template",
        sample_csv.to_csv(index=False),
        file_name="nifty_option_chain_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload option-chain CSV",
        type=["csv"],
        key="nifty_option_csv"
    )

    if uploaded_file is None:

        st.warning("Please upload an option-chain CSV.")

        st.stop()

    try:

        option_chain = pd.read_csv(uploaded_file)

        option_chain.columns = [
            str(col).strip().upper()
            for col in option_chain.columns
        ]

        required_columns = [
            "STRIKE",
            "CE_LTP",
            "PE_LTP"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in option_chain.columns
        ]

        if missing_columns:

            st.error(
                "Missing required CSV columns: "
                + ", ".join(missing_columns)
            )

            st.stop()

        for col in required_columns:

            option_chain[col] = pd.to_numeric(
                option_chain[col],
                errors="coerce"
            )

        option_chain = option_chain.dropna(
            subset=required_columns
        )

        option_chain = option_chain.rename(
            columns={
                "STRIKE": "Strike"
            }
        )

        if option_chain.empty:

            st.error("No valid option-chain records found.")

            st.stop()

        if (
            (option_chain["Strike"] <= 0).any()
            or (option_chain["CE_LTP"] <= 0).any()
            or (option_chain["PE_LTP"] <= 0).any()
        ):

            st.error(
                "Strike prices and premiums must be positive."
            )

            st.stop()

        # Remove duplicate strikes
        option_chain = option_chain.drop_duplicates(
            subset=["Strike"],
            keep="last"
        )

        # Optional market information
        optional_columns = [
            "CE_OI",
            "PE_OI",
            "CE_VOLUME",
            "PE_VOLUME"
        ]

        for col in optional_columns:

            if col in option_chain.columns:

                option_chain[col] = pd.to_numeric(
                    option_chain[col],
                    errors="coerce"
                )

        st.success(
            f"Successfully loaded {len(option_chain)} option contracts."
        )

    except Exception as e:

        st.error(f"CSV error: {e}")

        st.stop()


# -------------------------
# DISPLAY OPTION CHAIN
# -------------------------

option_chain = option_chain.sort_values(
    "Strike"
).reset_index(drop=True)

st.dataframe(
    option_chain,
    width="stretch",
    hide_index=True
)

st.metric(
    "Available Strike Contracts",
    len(option_chain)
)

st.caption(
    "CSV data is only as current as the uploaded file. "
    "Check its expiry, timestamp and source before trading."
)


# -------------------------
# STRIKE PRICE SELECTION
# -------------------------

st.subheader("3. CALL / PUT Strike Selection")

if signal == "BUY CALL":
    selected_side = "CALL"
elif signal == "BUY PUT":
    selected_side = "PUT"
else:
    selected_side = "CALL"

strike_mode = st.selectbox(
    "Strike selection",
    [
        "ATM",
        "1 OTM",
        "2 OTM",
        "1 ITM",
        "2 ITM"
    ]
)

offset_map = {
    "ATM": 0,
    "1 OTM": 1,
    "2 OTM": 2,
    "1 ITM": -1,
    "2 ITM": -2
}

offset = offset_map[strike_mode]

if selected_side == "CALL":
    target_strike = atm_strike + offset * 50
    premium_column = "CE_LTP"
else:
    target_strike = atm_strike - offset * 50
    premium_column = "PE_LTP"

available_strikes = option_chain["Strike"].dropna().unique()

selected_strike = min(
    available_strikes,
    key=lambda x: abs(x - target_strike)
)

selected_row = option_chain[
    option_chain["Strike"] == selected_strike
].iloc[0]

entry_price = float(selected_row[premium_column])

s1, s2, s3 = st.columns(3)

s1.metric("NIFTY ATM Strike", f"{atm_strike}")
s2.metric("Selected Strike", f"{selected_strike:.0f}")
s3.metric(
    "Selected Option",
    f"NIFTY {selected_strike:.0f} {selected_side}"
)

st.metric(
    "Option Premium",
    f"₹{entry_price:,.2f}"
)

# -------------------------
# OPTION PREMIUM ANALYSIS
# -------------------------

st.subheader("4. Option Premium Analysis")

if selected_side == "CALL":
    intrinsic_value = max(price - selected_strike, 0)
else:
    intrinsic_value = max(selected_strike - price, 0)

time_value_estimate = max(
    0,
    entry_price - intrinsic_value
)

p1, p2, p3 = st.columns(3)

p1.metric(
    "Option Premium",
    f"₹{entry_price:.2f}"
)

p2.metric(
    "Intrinsic Value",
    f"₹{intrinsic_value:.2f}"
)

p3.metric(
    "Time Value Estimate",
    f"₹{time_value_estimate:.2f}"
)

st.caption(
    "Intrinsic and time value are estimates derived from the "
    "uploaded or simulated premium. They are not a volatility forecast."
)

# -------------------------
# ENTRY / STOP LOSS / TARGET
# -------------------------

st.subheader("5. Entry, Stop Loss & Target")

stop_loss = entry_price * (
    1 - stop_percent / 100
)

target_price = entry_price * (
    1 + target_percent / 100
)

risk_per_unit = entry_price - stop_loss
reward_per_unit = target_price - entry_price

risk_per_lot = risk_per_unit * lot_size
reward_per_lot = reward_per_unit * lot_size

a1, a2, a3 = st.columns(3)

a1.metric("Entry Price", f"₹{entry_price:.2f}")
a2.metric("Stop Loss", f"₹{stop_loss:.2f}")
a3.metric("Target", f"₹{target_price:.2f}")

a1, a2, a3 = st.columns(3)

a1.metric("Risk per Lot", f"₹{risk_per_lot:,.2f}")
a2.metric("Potential Reward", f"₹{reward_per_lot:,.2f}")

rr_ratio = (
    reward_per_unit / risk_per_unit
    if risk_per_unit > 0 else 0
)

a3.metric("Risk / Reward", f"1 : {rr_ratio:.2f}")

# -------------------------
# PAPER ORDER EXECUTION
# -------------------------

st.subheader("6. Virtual Order Execution")

st.write("Trading capital:", f"₹{capital:,.2f}")

risk_allowed = risk_per_lot <= max_risk

daily_limit_reached = today_pnl <= -daily_loss_limit

if not risk_allowed:
    st.warning(
        f"Order blocked: One lot risks ₹{risk_per_lot:,.2f}, "
        f"above your ₹{max_risk:,.2f} risk budget."
    )

if daily_limit_reached:
    st.error("Daily loss limit reached. No new paper trades allowed.")

if signal == "NO TRADE":
    st.warning(
        "AI signal is NO TRADE. Wait for a valid CALL or PUT signal."
    )

if capital <= 0:
    st.error("Account capital is exhausted.")

can_place_order = (
    signal in ["BUY CALL", "BUY PUT"]
    and risk_allowed
    and not daily_limit_reached
    and capital > 0
)

if st.button(
    f"🟢 Place Virtual BUY {selected_side}",
    disabled=not can_place_order,
    width="stretch"
):

    trade = {
        "Trade ID": st.session_state.next_trade_id,
        "Entry Time": str(pd.Timestamp.now()),
        "Option": f"NIFTY {selected_strike:.0f} {selected_side}",
        "Side": selected_side,
        "Strike": float(selected_strike),
        "Entry Price": entry_price,
        "Stop Loss": stop_loss,
        "Target": target_price,
        "Lot Size": int(lot_size),
        "Lots": 1,
        "Quantity": int(lot_size)
    }

    st.session_state.open_positions.append(trade)

    st.session_state.next_trade_id += 1

    st.success("Virtual paper order placed successfully!")

# -------------------------
# OPEN POSITIONS
# -------------------------

st.subheader("7. Open Paper Positions")

if st.session_state.open_positions:

    for position in st.session_state.open_positions:

        trade_id = position["Trade ID"]

        with st.container(border=True):

            st.write(
                f"**Trade #{trade_id}: {position['Option']}**"
            )

            st.write(
                f"Entry: ₹{position['Entry Price']:.2f} | "
                f"SL: ₹{position['Stop Loss']:.2f} | "
                f"Target: ₹{position['Target']:.2f}"
            )

            exit_price = st.number_input(
                "Current / Exit Option Premium",
                min_value=0.05,
                value=float(position["Entry Price"]),
                step=0.05,
                key=f"exit_price_{trade_id}"
            )

            unrealized_pnl = (
                exit_price - position["Entry Price"]
            ) * position["Quantity"]

            st.write(
                f"Estimated P&L: ₹{unrealized_pnl:,.2f}"
            )

            if st.button(
                "Close Virtual Position",
                key=f"close_trade_{trade_id}"
            ):

                closed_trade = position.copy()

                closed_trade["Exit Time"] = str(
                    pd.Timestamp.now()
                )

                closed_trade["Exit Price"] = float(exit_price)

                closed_trade["P&L"] = float(unrealized_pnl)

                st.session_state.closed_trades.append(
                    closed_trade
                )

                st.session_state.capital += unrealized_pnl

                st.session_state.open_positions = [
                    p for p in st.session_state.open_positions
                    if p["Trade ID"] != trade_id
                ]

                st.success("Virtual position closed!")
                st.rerun()

else:
    st.info("No open paper positions.")

# -------------------------
# CLOSED TRADE HISTORY
# -------------------------

st.subheader("8. Paper Trading History")

if st.session_state.closed_trades:

    trades_df = pd.DataFrame(
        st.session_state.closed_trades
    )

    st.dataframe(
        trades_df,
        width="stretch",
        hide_index=True
    )

    total_trades = len(trades_df)

    winning_trades = (
        trades_df["P&L"] > 0
    ).sum()

    losing_trades = (
        trades_df["P&L"] < 0
    ).sum()

    total_pnl = trades_df["P&L"].sum()

    win_rate = (
        winning_trades / total_trades * 100
    )

    h1, h2, h3, h4 = st.columns(4)

    h1.metric("Total Trades", total_trades)
    h2.metric("Winning Trades", int(winning_trades))
    h3.metric("Losing Trades", int(losing_trades))
    h4.metric("Win Rate", f"{win_rate:.1f}%")

    st.metric(
        "Total Realized P&L",
        f"₹{total_pnl:,.2f}"
    )

    st.download_button(
        "Download Trading History",
        trades_df.to_csv(index=False),
        file_name="nifty_paper_trading_history.csv",
        mime="text/csv"
    )

else:
    st.info("Your completed trades will appear here.")

# -------------------------
# CAPITAL TRACKER
# -------------------------

st.divider()
st.subheader("9. Virtual Capital Tracker")

initial_capital = 25000.0

final_capital = st.session_state.capital

total_profit = final_capital - initial_capital

c1, c2, c3 = st.columns(3)

c1.metric(
    "Initial Capital",
    f"₹{initial_capital:,.2f}"
)

c2.metric(
    "Current Capital",
    f"₹{final_capital:,.2f}"
)

c3.metric(
    "Net Profit / Loss",
    f"₹{total_profit:,.2f}",
    delta=f"{total_profit:,.2f}"
)

st.progress(
    max(0.0, min(1.0, final_capital / initial_capital))
)

st.caption(
    "Paper trading only. Trades are simulated, and capital changes "
    "only when you manually close a virtual position. Brokerage, "
    "taxes, slippage and market impact are not included."
)


# ==========================================
# MACHINE LEARNING MODEL
# ==========================================

st.divider()

st.header("🤖 NIFTY Machine Learning Prediction")

if st.button("Train / Refresh ML Prediction"):

    with st.spinner(
        "Training Random Forest model using historical NIFTY data..."
    ):

        try:
            result = train_nifty_model()

            st.session_state.ml_result = result
            st.session_state.ml_result_time = pd.Timestamp.now()

            st.rerun()

        except Exception as e:
            st.error(f"ML prediction error: {e}")

"""NIFTY/BANKNIFTY research and simulated paper order ledger. No live orders."""
import numpy as np
import pandas as pd
import streamlit as st
import requests
import hmac
import plotly.graph_objects as go
from datetime import date, timedelta

st.set_page_config(page_title="Options Research Lab", layout="wide")
st.title("NIFTY / BANKNIFTY Options Research Lab")
# Credentials are configured in Streamlit Cloud secrets, never in GitHub.
try:
    login_user = st.secrets["APP_USERNAME"]
    login_pass = st.secrets["APP_PASSWORD"]
except (KeyError, FileNotFoundError):
    st.error("App login not configured. Set APP_USERNAME and APP_PASSWORD in Streamlit Cloud Secrets.")
    st.stop()
if not st.session_state.get("authenticated", False):
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in")
    if submitted:
        if hmac.compare_digest(username, str(login_user)) and hmac.compare_digest(password, str(login_pass)):
            st.session_state.authenticated = True
            st.rerun()
        else:
            st.error("Incorrect username or password")
    st.stop()
if st.sidebar.button("Log out"):
    st.session_state.authenticated = False
    st.rerun()

st.warning("Research and paper trading only. Upstox option-chain snapshots require your own token. No live orders. Demo data is synthetic.")
market = st.selectbox("Underlying", ["NIFTY", "BANKNIFTY"])
capital = st.number_input("Virtual capital (INR)", min_value=10000, value=100000, step=10000)
risk_pct = st.slider("Maximum risk per trade (%)", 0.1, 1.0, 0.5, 0.1)
source = st.radio("Data source", ["Synthetic demo", "Upload 5-minute index OHLC CSV"])
if source == "Upload 5-minute index OHLC CSV":
    file = st.file_uploader("CSV columns: datetime,open,high,low,close", type="csv")
    if file is None:
        st.info("Upload historical 5-minute index candles to calculate signals.")
        st.stop()
    df = pd.read_csv(file)
    required = {"datetime", "open", "high", "low", "close"}
    if not required.issubset(df.columns):
        st.error("Missing required CSV columns: datetime,open,high,low,close")
        st.stop()
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["datetime", "open", "high", "low", "close"]).sort_values("datetime")
else:
    rng = np.random.default_rng(42)
    n = 240
    base = 25000 if market == "NIFTY" else 55000
    close = base + np.cumsum(rng.normal(0, 18 if market == "NIFTY" else 45, n))
    df = pd.DataFrame({"datetime": pd.date_range("2026-01-01", periods=n, freq="5min"), "close": close})
    df["open"] = df["close"].shift(1).fillna(base)
    df["high"] = df[["open", "close"]].max(axis=1) + 5
    df["low"] = df[["open", "close"]].min(axis=1) - 5
if len(df) < 40 or (df["close"] <= 0).any():
    st.error("Need at least 40 valid positive-price candles.")
    st.stop()
df["ema9"] = df.close.ewm(span=9, adjust=False).mean()
df["ema21"] = df.close.ewm(span=21, adjust=False).mean()
delta = df.close.diff()
gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False, min_periods=14).mean()
rs = gain / loss.replace(0, np.nan)
df["rsi"] = 100 - 100/(1 + rs)
df["signal"] = np.select([(df.ema9 > df.ema21) & df.rsi.between(52, 70), (df.ema9 < df.ema21) & df.rsi.between(30, 48)], ["CE WATCH", "PE WATCH"], default="NO TRADE")
last = df.iloc[-1]
a,b,c = st.columns(3)
a.metric("Index close", f"{last.close:,.2f}")
b.metric("RSI (14)", f"{last.rsi:.1f}" if pd.notna(last.rsi) else "N/A")
c.metric("Research signal", last.signal)
st.line_chart(df.set_index("datetime")[["close", "ema9", "ema21"]])
st.subheader("Latest signals")
st.dataframe(df[["datetime", "close", "rsi", "signal"]].tail(20).iloc[::-1], hide_index=True)
st.subheader("Paper-trade risk calculator")
option_entry = st.number_input("Hypothetical option premium (INR)", min_value=1.0, value=200.0)
stop_pct = st.slider("Option premium stop-loss (%)", 5, 40, 20)
lot = st.number_input("Contract lot size (verify with broker)", min_value=1, value=65 if market == "NIFTY" else 30)
loss_per_lot = option_entry * stop_pct/100 * lot
lots = int((capital * risk_pct/100) // loss_per_lot) if loss_per_lot else 0
st.write(f"Risk budget: ₹{capital*risk_pct/100:,.2f} | Estimated stop loss per lot: ₹{loss_per_lot:,.2f} | Maximum whole lots: {lots}")
st.caption("Signals use index candles, not option-chain prices. Paper orders use manually entered option quotes. No AI model is trained in this MVP.")

st.subheader("Candlestick, liquidity sweep and institutional activity watch")
st.caption("Research signals from index OHLC candles. 'Institutional activity' is a proxy, NOT verified institutional entry. No volume/order-flow proof is available from OHLC alone.")
view = df.tail(100).copy()
fig = go.Figure(data=[go.Candlestick(x=view.datetime, open=view.open, high=view.high, low=view.low, close=view.close, name="Candles")])
fig.add_trace(go.Scatter(x=view.datetime, y=view.ema9, name="EMA 9", mode="lines"))
fig.add_trace(go.Scatter(x=view.datetime, y=view.ema21, name="EMA 21", mode="lines"))
fig.update_layout(height=460, xaxis_rangeslider_visible=False, title="Candlestick chart (synthetic if demo mode)")
st.plotly_chart(fig, use_container_width=True)

# Prior completed bars only: rolling swing levels are shifted to prevent look-ahead.
window = st.slider("Sweep lookback candles", 5, 30, 10)
df["prior_high"] = df.high.rolling(window).max().shift(1)
df["prior_low"] = df.low.rolling(window).min().shift(1)
df["bull_sweep"] = (df.low < df.prior_low) & (df.close > df.prior_low) & (df.close > df.open)
df["bear_sweep"] = (df.high > df.prior_high) & (df.close < df.prior_high) & (df.close < df.open)
body = (df.close - df.open).abs()
range_ = (df.high - df.low).replace(0, np.nan)
lower_wick = df[["open", "close"]].min(axis=1) - df.low
upper_wick = df.high - df[["open", "close"]].max(axis=1)
df["hammer"] = (lower_wick >= 2 * body) & (upper_wick <= body) & (body / range_ <= 0.35)
df["shooting_star"] = (upper_wick >= 2 * body) & (lower_wick <= body) & (body / range_ <= 0.35)
df["bull_engulf"] = (df.close > df.open) & (df.close.shift(1) < df.open.shift(1)) & (df.open <= df.close.shift(1)) & (df.close >= df.open.shift(1))
df["bear_engulf"] = (df.close < df.open) & (df.close.shift(1) > df.open.shift(1)) & (df.open >= df.close.shift(1)) & (df.close <= df.open.shift(1))
latest = df.iloc[-1]
pattern_labels = [name for col, name in [("hammer", "Hammer"), ("shooting_star", "Shooting Star"), ("bull_engulf", "Bullish Engulfing"), ("bear_engulf", "Bearish Engulfing")] if bool(latest[col])]
sweep_label = "Bullish liquidity sweep" if bool(latest.bull_sweep) else "Bearish liquidity sweep" if bool(latest.bear_sweep) else "No sweep detected"
# This is a watch classification, not proof of smart money/institutional orders.
institutional_watch = "Possible bullish absorption" if bool(latest.bull_sweep) and latest.ema9 > latest.ema21 else "Possible bearish distribution" if bool(latest.bear_sweep) and latest.ema9 < latest.ema21 else "Unconfirmed"
c1,c2,c3 = st.columns(3)
c1.metric("Latest candle pattern", ", ".join(pattern_labels) if pattern_labels else "None")
c2.metric("Liquidity sweep", sweep_label)
c3.metric("Institutional activity proxy", institutional_watch)
if bool(latest.bull_sweep) and (bool(latest.hammer) or bool(latest.bull_engulf)) and latest.ema9 > latest.ema21:
    st.success("Early CE WATCH: bullish sweep + reversal candle + EMA alignment. Requires option premium/liquidity confirmation.")
elif bool(latest.bear_sweep) and (bool(latest.shooting_star) or bool(latest.bear_engulf)) and latest.ema9 < latest.ema21:
    st.warning("Early PE WATCH: bearish sweep + reversal candle + EMA alignment. Requires option premium/liquidity confirmation.")
else:
    st.info("No combined sweep-and-candlestick entry signal on latest candle.")
st.dataframe(df[["datetime", "prior_high", "prior_low", "bull_sweep", "bear_sweep", "hammer", "shooting_star", "bull_engulf", "bear_engulf"]].tail(20).iloc[::-1], hide_index=True)

st.subheader("Professional indicator dashboard")
# Wilder ATR / ADX, and Supertrend; use closed candles only for actual alerts.
prev_close = df.close.shift(1)
tr = pd.concat([(df.high-df.low), (df.high-prev_close).abs(), (df.low-prev_close).abs()], axis=1).max(axis=1)
atr = tr.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
up = df.high.diff()
down = -df.low.diff()
plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr.replace(0, np.nan)
minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False, min_periods=14).mean() / atr.replace(0, np.nan)
dx = 100 * (plus_di-minus_di).abs() / (plus_di+minus_di).replace(0, np.nan)
adx = dx.ewm(alpha=1/14, adjust=False, min_periods=14).mean()
mid = (df.high+df.low)/2
upper = mid+3*atr
lower = mid-3*atr
st_values = [float('nan')]*len(df)
st_dir = [0]*len(df)
fu = upper.to_numpy().copy()
fl = lower.to_numpy().copy()
cl = df.close.to_numpy()
for i in range(1, len(df)):
    if not np.isfinite(fu[i]) or not np.isfinite(fl[i]):
        continue
    if np.isfinite(fu[i-1]) and (fu[i] >= fu[i-1]) and cl[i-1] <= fu[i-1]:
        fu[i] = fu[i-1]
    if np.isfinite(fl[i-1]) and (fl[i] <= fl[i-1]) and cl[i-1] >= fl[i-1]:
        fl[i] = fl[i-1]
    prior = st_dir[i-1]
    if prior == 0:
        st_dir[i] = 1 if cl[i] >= mid.iloc[i] else -1
    elif prior == 1:
        st_dir[i] = -1 if cl[i] < fl[i] else 1
    else:
        st_dir[i] = 1 if cl[i] > fu[i] else -1
    st_values[i] = fl[i] if st_dir[i] == 1 else fu[i]
df['atr14'] = atr
df['adx14'] = adx
df['plus_di'] = plus_di
df['minus_di'] = minus_di
df['supertrend'] = st_values
df['st_dir'] = st_dir
# ADR is based on actual daily high-low range, never a rolling 5-minute ATR.
df['day'] = df.datetime.dt.date
daily = df.groupby('day').agg(day_high=('high','max'),day_low=('low','min'))
daily['range'] = daily.day_high-daily.day_low
adr = daily['range'].shift(1).rolling(14, min_periods=14).mean()
last_ind = df.iloc[-1]
adr_val = adr.iloc[-1] if len(adr) else float('nan')
c1,c2,c3,c4 = st.columns(4)
c1.metric('Supertrend (ATR 14, multiplier 3)', 'Bullish' if last_ind.st_dir == 1 else 'Bearish' if last_ind.st_dir == -1 else 'N/A')
c2.metric('ADX 14', f'{last_ind.adx14:.1f}' if pd.notna(last_ind.adx14) else 'N/A')
c3.metric('RSI 14', f'{last_ind.rsi:.1f}' if pd.notna(last_ind.rsi) else 'N/A')
c4.metric('ADR 14 (points)', f'{adr_val:.1f}' if pd.notna(adr_val) else 'N/A')
st.caption('Supertrend here uses multiplier 3 and ATR 14; ADR requires at least 15 completed trading days of candles. Demo data is synthetic and not suitable for prediction.')
st.subheader('Ask AI: Explain the market outlook')
question = st.selectbox('Ask about', ['Aaj ka trend kya hai aur kyun?', 'CE ya PE watch kab?', 'Prediction invalid kab hoga?', 'Institutional entry confirm hai?'])
valid = all(pd.notna(x) for x in [last_ind.adx14,last_ind.rsi,last_ind.atr14]) and last_ind.st_dir != 0
bull = valid and last_ind.st_dir == 1 and last_ind.ema9 > last_ind.ema21 and last_ind.plus_di > last_ind.minus_di
bear = valid and last_ind.st_dir == -1 and last_ind.ema9 < last_ind.ema21 and last_ind.minus_di > last_ind.plus_di
strong = valid and last_ind.adx14 >= 25
bias = 'Strong Bullish' if bull and strong else 'Bullish Watch' if bull else 'Strong Bearish' if bear and strong else 'Bearish Watch' if bear else 'Mixed / No Trade'
if question == 'Aaj ka trend kya hai aur kyun?':
    st.write(f'**Rule-based outlook: {bias}.** Supertrend direction {"up" if last_ind.st_dir == 1 else "down" if last_ind.st_dir == -1 else "unavailable"}; ADX {last_ind.adx14:.1f}; +DI {last_ind.plus_di:.1f}, -DI {last_ind.minus_di:.1f}; RSI {last_ind.rsi:.1f}. These are technical conditions, not a calibrated AI forecast.')
elif question == 'CE ya PE watch kab?':
    st.write('CE watch only when Supertrend and EMA align bullishly, +DI exceeds -DI, and price action confirms a breakout or bullish sweep. Reverse for PE. Confirm option spread, liquidity, and premium before any paper entry. Current classification: **'+bias+'**.')
elif question == 'Prediction invalid kab hoga?':
    st.write(f'Current Supertrend reference: {last_ind.supertrend:.2f} index points. A close across the opposite side, conflicting DI/EMA, or loss of key swing support/resistance weakens this view. Not an automatic stop order.')
else:
    st.write('**No.** OHLC candles and sweeps cannot prove institutional orders. Real order-flow, volume and OI confirmation are needed, and even those are indirect evidence.')
st.caption('This Ask AI panel is an explainable rules engine, not a trained LLM or self-learning model. No profit probability is asserted. Upload genuine complete historical data for meaningful signals.')

st.subheader("Upstox live option chain (read-only)")
st.caption("Optional: paste a valid Upstox access token for market data. Token stays in this Streamlit session and is not written to the trade log. Never share it with anyone.")
upstox_token = st.text_input("Upstox access token", type="password")
expiry_keyword = st.selectbox("Expiry selection", ["current_month", "next_month", "current_week", "next_week"], help="Bank Nifty may not have weekly contracts; use monthly for Bank Nifty.")
if "upstox_chain" not in st.session_state:
    st.session_state.upstox_chain = []
if st.button("Fetch Upstox option chain"):
    st.session_state.upstox_chain = []
    if not upstox_token.strip():
        st.error("Enter a valid access token first.")
    else:
        try:
            response = requests.get("https://api.upstox.com/v2/option/chain", params={"instrument_key": "NSE_INDEX|Nifty 50" if market == "NIFTY" else "NSE_INDEX|Nifty Bank", "expiry_date": expiry_keyword}, headers={"Authorization": "Bearer " + upstox_token.strip(), "Accept": "application/json"}, timeout=15)
            response.raise_for_status()
            payload = response.json()
            if payload.get("status") != "success" or not isinstance(payload.get("data"), list):
                raise ValueError("Upstox did not return a valid option chain")
            st.session_state.upstox_chain = payload["data"]
            st.success("Option chain fetched. Quotes are snapshots, not streaming prices.")
        except (requests.RequestException, ValueError) as exc:
            st.error(f"Upstox data unavailable: {type(exc).__name__}. Check token, expiry and network.")
if st.session_state.upstox_chain:
    rows = []
    for item in st.session_state.upstox_chain:
        for option_side, field in [("CE", "call_options"), ("PE", "put_options")]:
            option = item.get(field) or {}
            md = option.get("market_data") or {}
            rows.append({"strike": item.get("strike_price"), "side": option_side, "instrument_key": option.get("instrument_key"), "ltp": md.get("ltp"), "bid": md.get("bid_price"), "ask": md.get("ask_price"), "oi": md.get("oi"), "volume": md.get("volume")})
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("For paper trading, enter the selected contract's current premium below. Verify expiry, strike and lot size. No real order is placed.")

st.subheader("Market session and holiday monitor")
st.caption("Uses Upstox NSE/NFO status and current-year holiday calendar. Click Refresh to update; this is not an automatic background alert service.")
if "session_status" not in st.session_state:
    st.session_state.session_status = {}
if "holiday_records" not in st.session_state:
    st.session_state.holiday_records = []
if st.button("Refresh market status and holidays"):
    try:
        headers = {"Accept": "application/json"}
        if upstox_token.strip():
            headers["Authorization"] = "Bearer " + upstox_token.strip()
        statuses = {}
        for exchange in ["NSE", "NFO"]:
            resp = requests.get(f"https://api.upstox.com/v2/market/status/{exchange}", headers=headers, timeout=12)
            resp.raise_for_status()
            body = resp.json()
            statuses[exchange] = (body.get("data") or {}).get("status", "UNKNOWN")
        resp = requests.get("https://api.upstox.com/v2/market/holidays", headers=headers, timeout=12)
        resp.raise_for_status()
        holidays = resp.json().get("data", [])
        if not isinstance(holidays, list):
            raise ValueError("Invalid holiday data")
        st.session_state.session_status = statuses
        st.session_state.holiday_records = holidays
    except (requests.RequestException, ValueError):
        st.error("Could not refresh Upstox status/holidays. Check API token or connection.")
status = st.session_state.session_status
if status:
    c1, c2 = st.columns(2)
    c1.metric("NSE cash session", status.get("NSE", "UNKNOWN"))
    c2.metric("NFO options session", status.get("NFO", "UNKNOWN"))
    if status.get("NFO") != "NORMAL_OPEN":
        st.warning("NFO not confirmed open. Avoid initiating new paper positions using stale prices.")
records = st.session_state.holiday_records
nfo_holidays = []
for item in records:
    if "NFO" in (item.get("closed_exchanges") or []) and item.get("holiday_type") == "TRADING_HOLIDAY":
        try:
            d = date.fromisoformat(item["date"])
            nfo_holidays.append({"date": d, "description": item.get("description", "Trading holiday")})
        except (ValueError, KeyError):
            pass
nfo_holidays.sort(key=lambda x: x["date"])
if records:
    st.write("Upcoming NFO trading holidays")
    st.dataframe(pd.DataFrame([{"date": str(x["date"]), "holiday": x["description"]} for x in nfo_holidays if x["date"] >= date.today()][:12]), hide_index=True)
expiry_watch = st.date_input("Expiry date to monitor (confirm actual listed contract expiry)", key="expiry_watch")
lead_days = st.slider("Advance holiday alert window (calendar days)", 1, 10, 5)
if nfo_holidays:
    alerts = [x for x in nfo_holidays if date.today() <= x["date"] <= expiry_watch and (expiry_watch - x["date"]).days <= lead_days]
    for x in alerts:
        st.warning(f"Holiday near expiry: {x['date']} ({x['description']}), { (expiry_watch - x['date']).days } calendar days before selected expiry. Verify contract expiry with Upstox.")
    if any(x["date"] == expiry_watch for x in nfo_holidays):
        st.error("Selected expiry falls on an NFO holiday. Choose the actual exchange-listed expiry, not an assumed adjusted date.")
    if date.today() <= expiry_watch <= date.today() + timedelta(days=2):
        st.info("Expiry is within two calendar days. Review premium decay, spreads and liquidity.")
else:
    st.caption("Fetch the holiday calendar to activate expiry proximity alerts. The calendar covers the API's current year only.")

st.subheader("Paper trading simulator")
st.info("Manual option premium quotes only. Trades and P&L are simulated; data is held in this browser session, not saved permanently.")
if "paper_trades" not in st.session_state:
    st.session_state.paper_trades = []
if "paper_position" not in st.session_state:
    st.session_state.paper_position = None
if "paper_realized" not in st.session_state:
    st.session_state.paper_realized = 0.0
if "paper_halted" not in st.session_state:
    st.session_state.paper_halted = False

max_daily_loss = capital * 0.02
risk_budget = capital * risk_pct / 100
side = st.selectbox("Option side", ["CE", "PE"])
strike = st.number_input("Strike price", min_value=1, value=25000 if market == "NIFTY" else 55000, step=50)
expiry = st.date_input("Contract expiry (verify with broker)")
quote = st.number_input("Current option premium quote (manual)", min_value=0.05, value=200.0, step=0.05)
stop_percent = st.slider("Stop-loss on option premium (%)", 5, 40, 20, key="paper_stop")
target_percent = st.slider("Target on option premium (%)", 5, 100, 40)
quantity_lots = st.number_input("Lots to paper trade", min_value=1, value=1, step=1)
fee_per_order = st.number_input("Estimated total fees per round trip (INR)", min_value=0.0, value=0.0, step=5.0)
slippage = st.number_input("Simulated adverse slippage per unit (INR)", min_value=0.0, value=0.0, step=0.5)
position = st.session_state.paper_position
if st.session_state.paper_realized <= -max_daily_loss:
    st.session_state.paper_halted = True
if position is None:
    potential_loss = (quote * stop_percent / 100 + 2 * slippage) * lot * quantity_lots + fee_per_order
    premium_cost = (quote + slippage) * lot * quantity_lots
    st.write(f"Premium outlay: ₹{premium_cost:,.2f} | Estimated stop risk: ₹{potential_loss:,.2f} | Risk budget: ₹{risk_budget:,.2f}")
    allowed = not st.session_state.paper_halted and potential_loss <= risk_budget and premium_cost <= capital and st.session_state.paper_realized > -max_daily_loss
    if st.button("Open PAPER BUY", disabled=not allowed):
        st.session_state.paper_position = {"market": market, "side": side, "strike": strike, "expiry": str(expiry), "lots": quantity_lots, "lot_size": lot, "entry": quote + slippage, "stop": (quote + slippage) * (1 - stop_percent / 100), "target": (quote + slippage) * (1 + target_percent / 100), "fee": fee_per_order, "slippage": slippage}
        st.rerun()
    if not allowed:
        st.warning("Order blocked by risk budget, capital limit or paper-trading halt.")
else:
    if position["market"] != market:
        st.warning("Switch back to the underlying used when opening this position.")
    exit_price = max(0.0, quote - position["slippage"])
    unrealized = (exit_price - position["entry"]) * position["lots"] * position["lot_size"] - position["fee"]
    st.write(f"Open: {position['market']} {position['strike']} {position['side']} | {position['lots']} lots | Entry ₹{position['entry']:.2f} | Stop ₹{position['stop']:.2f} | Target ₹{position['target']:.2f}")
    st.metric("Unrealized paper P&L after estimated fees", f"₹{unrealized:,.2f}")
    if quote <= position["stop"]:
        st.warning("Stop level reached according to manually entered quote. Close the paper trade below.")
    elif quote >= position["target"]:
        st.success("Target reached according to manually entered quote. Close the paper trade below.")
    if st.button("Close PAPER position at entered quote"):
        trade = dict(position)
        trade.update({"exit": exit_price, "pnl": unrealized})
        st.session_state.paper_trades.append(trade)
        st.session_state.paper_realized += unrealized
        st.session_state.paper_position = None
        if st.session_state.paper_realized <= -max_daily_loss:
            st.session_state.paper_halted = True
        st.rerun()

st.metric("Realized paper P&L", f"₹{st.session_state.paper_realized:,.2f}")
st.caption(f"Illustrative daily loss limit: ₹{max_daily_loss:,.2f}. This is a session-level cumulative limit, not a production daily reset. A browser refresh/session restart may clear trades.")
if st.session_state.paper_trades:
    st.dataframe(pd.DataFrame(st.session_state.paper_trades), hide_index=True)
    st.download_button("Export paper trade history CSV", pd.DataFrame(st.session_state.paper_trades).to_csv(index=False), "paper_trades.csv", "text/csv")
if st.button("Emergency halt paper trading"):
    st.session_state.paper_halted = True
    st.warning("New paper entries disabled for this session. Existing positions are not automatically closed.")


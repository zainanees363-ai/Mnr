import numpy as np
import pandas as pd
import yfinance as yf
import streamlit as st
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Candle AI Report", page_icon="📈", layout="centered")

SYMBOLS = {
    "EUR/USD": "EURUSD=X",
    "GBP/USD": "GBPUSD=X",
    "USD/JPY": "USDJPY=X",
    "USD/PKR": "USDPKR=X",
    "USD/INR": "USDINR=X",
    "Bitcoin": "BTC-USD",
}

TIMEFRAMES = {
    "Daily candles": ("2y", "1d"),
    "Hourly candles": ("60d", "1h"),
    "Thirty-Minute candles": ("30d", "30m"),
    "1-Minute candles": ("5d", "1m"),
}

FEATURES = [
    "return_1", "return_3", "return_5", "body", "range",
    "upper_wick", "lower_wick", "ma_10", "ma_20",
    "volatility_10", "rsi",
]

@st.cache_data(ttl=900, show_spinner=False)
def load_data(symbol, period, interval):
    df = yf.download(symbol, period=period, interval=interval, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna(subset=["Open", "High", "Low", "Close"])

def add_features(df):
    d = df.copy()
    d["return_1"] = d["Close"].pct_change()
    d["return_3"] = d["Close"].pct_change(3)
    d["return_5"] = d["Close"].pct_change(5)
    d["body"] = (d["Close"] - d["Open"]) / d["Open"]
    d["range"] = (d["High"] - d["Low"]) / d["Open"]
    d["upper_wick"] = (d["High"] - d[["Open", "Close"]].max(axis=1)) / d["Open"]
    d["lower_wick"] = (d[["Open", "Close"]].min(axis=1) - d["Low"]) / d["Open"]
    d["ma_10"] = d["Close"].rolling(10).mean() / d["Close"] - 1
    d["ma_20"] = d["Close"].rolling(20).mean() / d["Close"] - 1
    d["volatility_10"] = d["return_1"].rolling(10).std()

    delta = d["Close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    d["rsi"] = 100 - (100 / (1 + rs))
    return d

def analyse(raw):
    data = add_features(raw)
    data["target"] = (data["Close"].shift(-1) > data["Close"]).astype(int)

    valid_latest = data.dropna(subset=FEATURES)
    if valid_latest.empty:
        return None
    latest = valid_latest.iloc[[-1]][FEATURES]

    train = data.iloc[:-1].dropna(subset=FEATURES + ["target"])
    if len(train) < 100:
        return None

    split = int(len(train) * 0.8)
    x_train, y_train = train[FEATURES].iloc[:split], train["target"].iloc[:split]
    x_test, y_test = train[FEATURES].iloc[split:], train["target"].iloc[split:]

    if len(x_test) == 0:
        return None

    model = RandomForestClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=10, random_state=42
    )
    model.fit(x_train, y_train)

    test_accuracy = accuracy_score(y_test, model.predict(x_test))
    prob_up = float(model.predict_proba(latest)[0][1])

    return {
        "prob_up": prob_up,
        "accuracy": float(test_accuracy),
        "rsi": float(valid_latest["rsi"].iloc[-1]),
    }

def candle_chart(raw, n=60):
    view = raw.tail(n)
    fig = go.Figure(
        go.Candlestick(
            x=view.index,
            open=view["Open"],
            high=view["High"],
            low=view["Low"],
            close=view["Close"],
        )
    )
    fig.update_layout(
        height=350,
        margin=dict(l=10, r=10, t=10, b=10),
        xaxis_rangeslider_visible=False,
    )
    return fig

st.title("📈 Candle AI Report")
st.caption("A rough statistical guess for learning. Not financial advice.")

name = st.selectbox("Currency or asset", list(SYMBOLS.keys()))
tf_name = st.radio("Timeframe", list(TIMEFRAMES.keys()), horizontal=True)

if st.button("Run AI report", type="primary", use_container_width=True):
    period, interval = TIMEFRAMES[tf_name]
    with st.spinner("Downloading data and training the model..."):
        raw = load_data(SYMBOLS[name], period, interval)
        result = analyse(raw) if len(raw) > 0 else None

    if result is None:
        st.error("Not enough data came back. Try another asset or timeframe.")
    else:
        prob_up = result["prob_up"]
        direction = "UP 🟢" if prob_up >= 0.5 else "DOWN 🔴"
        confidence = max(prob_up, 1 - prob_up)

        st.plotly_chart(candle_chart(raw), use_container_width=True)

        c1, c2 = st.columns(2)
        c1.metric("Next candle view", direction)
        c2.metric("Model confidence", f"{confidence * 100:.1f}%")

        c3, c4 = st.columns(2)
        c3.metric("Past test accuracy", f"{result['accuracy'] * 100:.1f}%")
        c4.metric("RSI (14)", f"{result['rsi']:.1f}")

        last = raw.iloc[-1]
        st.write(
            f"Last candle on {raw.index[-1]}: open {float(last['Open']):.4f}, "
            f"close {float(last['Close']):.4f}, high {float(last['High']):.4f}, low {float(last['Low']):.4f}."
        )

        if result["accuracy"] < 0.55:
            st.warning(
                "Past test accuracy is close to 50%, so the model has no real edge. "
                "Treat this view as a coin flip."
            )
        else:
            st.info(
                "Even a better past score can fail on new data. "
                "Use stop-losses and risk only small amounts."
            )
else:
    st.write("Pick an asset and tap the button to get the report.")

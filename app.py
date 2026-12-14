import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import pandas_ta as ta
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Candle AI", layout="centered")
st.title("Candle AI - Next Candle Signal")

PAIRS = {
    "NZDJPY": "NZDJPY=X", "USDBRL": "USDBRL=X", "USDINR": "USDINR=X",
    "AUDNZD": "AUDNZD=X", "CADCHF": "CADCHF=X", "EURJPY": "EURJPY=X",
    "USDPHP": "USDPHP=X", "USDCAD": "USDCAD=X", "USDCHF": "USDCHF=X",
    "AUDCHF": "AUDCHF=X", "GBPNZD": "GBPNZD=X", "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X", "USDJPY": "USDJPY=X",
}

# interval -> (yfinance interval, period)
TIMEFRAMES = {
    "1m": ("1m", "7d"),
    "30m": ("30m", "60d"),
    "1h": ("1h", "730d"),
    "1d": ("1d", "10y"),
}

@st.cache_data(ttl=60)
def load_data(symbol, interval, period):
    df = yf.download(symbol, interval=interval, period=period, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()

def add_features(df):
    df = df.copy()
    df["sma20"] = ta.sma(df["Close"], length=20)
    df["rsi14"] = ta.rsi(df["Close"], length=14)
    macd = ta.macd(df["Close"])
    df["macd"] = macd.iloc[:, 0]
    df["macd_hist"] = macd.iloc[:, 1]
    df["macd_signal"] = macd.iloc[:, 2]
    df["dist_sma"] = (df["Close"] - df["sma20"]) / df["sma20"]
    df["ret1"] = df["Close"].pct_change()
    df["ret3"] = df["Close"].pct_change(3)
    # target: does the NEXT candle close higher than this one
    df["target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    return df

FEATURES = ["sma20", "rsi14", "macd", "macd_hist", "macd_signal",
            "dist_sma", "ret1", "ret3"]
def train_and_test(df):
    data = df.dropna(subset=FEATURES + ["target"]).copy()
    # last row has no next candle, so it is not labelled
    data = data.iloc[:-1]

    # TIME-BASED split: oldest 80% train, newest 20% test (no shuffling)
    split = int(len(data) * 0.8)
    train, test = data.iloc[:split], data.iloc[split:]

    X_train, y_train = train[FEATURES], train["target"]
    X_test, y_test = test[FEATURES], test["target"]

    # shallow trees to reduce overfitting
    base = GradientBoostingClassifier(
        n_estimators=100, max_depth=2, learning_rate=0.05,
        subsample=0.8, random_state=42,
    )
    # calibration makes the probability closer to real hit-rate
    model = CalibratedClassifierCV(base, method="sigmoid", cv=3)
    model.fit(X_train, y_train)

    test_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    # baseline: always guessing the most common direction
    baseline = max(y_test.mean(), 1 - y_test.mean())
    return model, train_acc, test_acc, baseline, len(test)

# ---------------- UI ----------------
pair = st.selectbox("Pair", list(PAIRS.keys()))
tf = st.selectbox("Timeframe", list(TIMEFRAMES.keys()))

if st.button("Generate report"):
    interval, period = TIMEFRAMES[tf]
    raw = load_data(PAIRS[pair], interval, period)

    if raw is None or len(raw) < 200:
        st.error("Not enough data for this pair and timeframe. Try another.")
        st.stop()

    df = add_features(raw)
    model, train_acc, test_acc, baseline, n_test = train_and_test(df)

    # signal from the latest COMPLETED candle
    last = df.dropna(subset=FEATURES).iloc[[-1]]
    prob_up = float(model.predict_proba(last[FEATURES])[0][1])
    prob_down = 1 - prob_up
    direction = "UP" if prob_up >= 0.5 else "DOWN"
    confidence = max(prob_up, prob_down)

    st.subheader(f"{pair} - {tf}")
    st.metric("Signal", direction)
    st.write(f"Model probability: {confidence*100:.1f}%")

    st.markdown("### Honest accuracy check")
    c1, c2, c3 = st.columns(3)
    c1.metric("Train accuracy", f"{train_acc*100:.1f}%")
    c2.metric("Test accuracy (unseen)", f"{test_acc*100:.1f}%")
    c3.metric("Always-guess baseline", f"{baseline*100:.1f}%")
    st.caption(f"Test used the newest {n_test} candles that the model never saw in training.")

    edge = test_acc - baseline
    if edge < 0.02:
        st.warning(
            "No real edge: test accuracy is about the same as simple guessing. "
            "Do not trade this signal with real money."
        )
    else:
        st.success(f"Small edge of {edge*100:.1f} points over guessing on unseen data. Still verify more before trading.")

    st.line_chart(raw["Close"].tail(200))

st.caption("Educational tool only. Not financial advice. Markets are risky, and short timeframes are mostly noise.")

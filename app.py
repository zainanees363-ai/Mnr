import sys
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


def load_data(symbol, period="2y", interval="1d"):
    df = yf.download(symbol, period=period, interval=interval, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    return df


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


FEATURES = [
    "return_1", "return_3", "return_5", "body", "range",
    "upper_wick", "lower_wick", "ma_10", "ma_20",
    "volatility_10", "rsi",
]


def build_report(symbol):
    raw = load_data(symbol)
    data = add_features(raw)

    # Target: 1 if the NEXT candle closes higher than this one.
    data["target"] = (data["Close"].shift(-1) > data["Close"]).astype(int)

    latest = data.iloc[[-1]][FEATURES]
    train = data.iloc[:-1].dropna(subset=FEATURES + ["target"])

    # Time-ordered split so the test never sees the future.
    split = int(len(train) * 0.8)
    x_train, y_train = train[FEATURES].iloc[:split], train["target"].iloc[:split]
    x_test, y_test = train[FEATURES].iloc[split:], train["target"].iloc[split:]

    model = RandomForestClassifier(
        n_estimators=300, max_depth=5, min_samples_leaf=10, random_state=42
    )
    model.fit(x_train, y_train)

    test_accuracy = accuracy_score(y_test, model.predict(x_test))
    prob_up = model.predict_proba(latest.fillna(0))[0][1]
    direction = "UP" if prob_up >= 0.5 else "DOWN"
    confidence = max(prob_up, 1 - prob_up)

    last = raw.iloc[-1]
    print("=" * 50)
    print(f"AI CANDLE REPORT: {symbol}")
    print("=" * 50)
    print(f"Last candle date : {raw.index[-1].date()}")
    print(f"Open / Close     : {last['Open']:.4f} / {last['Close']:.4f}")
    print(f"High / Low       : {last['High']:.4f} / {last['Low']:.4f}")
    print(f"RSI (14)         : {data['rsi'].iloc[-1]:.1f}")
    print("-" * 50)
    print(f"Next candle view : {direction}")
    print(f"Model confidence : {confidence * 100:.1f}%")
    print(f"Past test accuracy: {test_accuracy * 100:.1f}%")
    print("-" * 50)
    print("Warning: this is a rough statistical guess, not advice.")
    print("If test accuracy is near 50%, the model has no real edge.")


if __name__ == "__main__":
    # Examples: EURUSD=X, GBPUSD=X, USDJPY=X, USDPKR=X, BTC-USD
    symbol = sys.argv[1] if len(sys.argv) > 1 else "EURUSD=X"
    build_report(symbol)

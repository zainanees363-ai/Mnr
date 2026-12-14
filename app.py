import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

PAIRS = [
    'NZDJPY', 'USDBRL', 'USDINR', 'AUDNZD', 'CADCHF', 'EURJPY', 'USDPHP',
    'USDCAD', 'USDCHF', 'AUDCHF', 'GBPNZD', 'EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'NZDUSD',
]

# label -> (yfinance interval, period to download)
FRAMES = {
    '1 minute': ('1m', '5d'),
    '30 minutes': ('30m', '60d'),
    '1 hour': ('60m', '700d'),
    '1 day': ('1d', '10y'),
}


def load_data(pair, interval, period):
    df = yf.download(pair + '=X', interval=interval, period=period, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def make_features(df):
    f = pd.DataFrame(index=df.index)
    close = df['Close']
    f['ret1'] = close.pct_change(1)
    f['ret3'] = close.pct_change(3)
    f['ret10'] = close.pct_change(10)
    f['trend'] = close / close.rolling(20).mean() - 1
    f['vol'] = f['ret1'].rolling(20).std()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f['rsi'] = 100 - 100 / (1 + gain / (loss + 1e-12))
    f['range'] = (df['High'] - df['Low']) / close
    f['body'] = (close - df['Open']) / close
    return f


def analyse(pair, interval, period):
    df = load_data(pair, interval, period)
    if len(df) < 200:
        return None
    X = make_features(df)
    # label: does the NEXT candle close higher than this one
    y = (df['Close'].shift(-1) > df['Close']).astype(int)
    data = X.copy()
    data['y'] = y
    live = X.iloc[[-1]]  # the current candle, no answer yet
    data = data.iloc[:-1].dropna()
    # honest split: oldest 80% to train, newest 20% to test, no shuffling
    cut = int(len(data) * 0.8)
    train, test = data.iloc[:cut], data.iloc[cut:]
    model = GradientBoostingClassifier(n_estimators=100, max_depth=2)
    model.fit(train.drop(columns='y'), train['y'])
    test_acc = (model.predict(test.drop(columns='y')) == test['y']).mean()
    p_up = model.predict_proba(live.fillna(0))[0][1]
    return p_up, test_acc, len(test)


st.title('Candle Bias Meter')
st.caption('Chance of the next candle going up or down. Not a guarantee.')

chosen = st.multiselect('Pairs', PAIRS, default=['EURUSD'])

if st.button('Analyse now'):
    rows = []
    for pair in chosen:
        row = {'Pair': pair}
        ups = []
        for label, (interval, period) in FRAMES.items():
            try:
                res = analyse(pair, interval, period)
            except Exception:
                res = None
            if res is None:
                row[label] = 'no data'
                continue
            p_up, acc, n = res
            direction = 'UP' if p_up >= 0.5 else 'DOWN'
            conf = max(p_up, 1 - p_up) * 100
            row[label] = f'{direction} {conf:.0f}% (honest test {acc*100:.0f}%)'
            ups.append((label, p_up, acc))
        # combine: bigger timeframes get more weight, and only if all agree
        weights = {'1 minute': 1, '30 minutes': 2, '1 hour': 3, '1 day': 4}
        if ups:
            score = sum(weights[l] * (p - 0.5) for l, p, a in ups) / sum(weights[l] for l, p, a in ups)
            signs = {p >= 0.5 for l, p, a in ups}
            if len(signs) == 1:
                row['Overall'] = ('UP' if score > 0 else 'DOWN') + ' (all timeframes agree)'
            else:
                row['Overall'] = 'NO TRADE (timeframes disagree)'
        rows.append(row)
    st.dataframe(pd.DataFrame(rows))
    st.info('Trust the honest test number, not the confidence. If it is near 50%, the signal is only a coin flip.')
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

PAIRS = [
    'NZDJPY', 'USDBRL', 'USDINR', 'AUDNZD', 'CADCHF', 'EURJPY', 'USDPHP',
    'USDCAD', 'USDCHF', 'AUDCHF', 'GBPNZD', 'EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'NZDUSD',
]

FRAMES = {
    '1 minute': ('1m', '5d'),
    '30 minutes': ('30m', '60d'),
    '1 hour': ('60m', '700d'),
    '1 day': ('1d', '10y'),
}


def load_data(pair, interval, period):
    df = yf.download(pair + '=X', interval=interval, period=period, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()
def make_features(df):
    f = pd.DataFrame(index=df.index)
    close = df['Close']
    f['ret1'] = close.pct_change(1)
    f['ret3'] = close.pct_change(3)
    f['ret10'] = close.pct_change(10)
    f['trend'] = close / close.rolling(20).mean() - 1
    f['vol'] = f['ret1'].rolling(20).std()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f['rsi'] = 100 - 100 / (1 + gain / (loss + 1e-12))
    f['range'] = (df['High'] - df['Low']) / close
    f['body'] = (close - df['Open']) / close
    return f


def analyse(pair, interval, period):
    df = load_data(pair, interval, period)
    if len(df) < 200:
        return None
    X = make_features(df)
    y = (df['Close'].shift(-1) > df['Close']).astype(int)
    data = X.copy()
    data['y'] = y
    live = X.iloc[[-1]]
    data = data.iloc[:-1].dropna()
    cut = int(len(data) * 0.8)
    train, test = data.iloc[:cut], data.iloc[cut:]
    model = GradientBoostingClassifier(n_estimators=100, max_depth=2)
    model.fit(train.drop(columns='y'), train['y'])
    test_acc = (model.predict(test.drop(columns='y')) == test['y']).mean()
    p_up = model.predict_proba(live.fillna(0))[0][1]
    return p_up, test_acc, len(test)
st.title('Candle Bias Meter')
st.caption('Chance of the next candle going up or down. Not a guarantee.')

chosen = st.multiselect('Pairs', PAIRS, default=['EURUSD']),key=pairs_select)

if st.button('Analyse now'):
    rows = []
    weights = {'1 minute': 1, '30 minutes': 2, '1 hour': 3, '1 day': 4}
    for pair in chosen:
        row = {'Pair': pair}
        ups = []
        for label, (interval, period) in FRAMES.items():
            try:
                res = analyse(pair, interval, period)
            except Exception:
                res = None
            if res is None:
                row[label] = 'no data'
                continue
            p_up, acc, n = res
            direction = 'UP' if p_up >= 0.5 else 'DOWN'
            conf = max(p_up, 1 - p_up) * 100
            row[label] = f'{direction} {conf:.0f}% (honest test {acc*100:.0f}%)'
            ups.append((label, p_up, acc))
        if ups:
            score = sum(weights[l] * (p - 0.5) for l, p, a in ups) / sum(weights[l] for l, p, a in ups)
            signs = {p >= 0.5 for l, p, a in ups}
            if len(signs) == 1:
                row['Overall'] = ('UP' if score > 0 else 'DOWN') + ' (all timeframes agree)'
            else:
                row['Overall'] = 'NO TRADE (timeframes disagree)'
        rows.append(row)
    st.dataframe(pd.DataFrame(rows))
    st.info('Trust the honest test number, not the confidence. If it is near 50%, the signal is only a coin flip.')
import streamlit as st
import yfinance as yf
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

PAIRS = ['NZDJPY', 'USDBRL', 'USDINR', 'AUDNZD', 'CADCHF', 'EURJPY', 'USDPHP',
         'USDCAD', 'USDCHF', 'AUDCHF', 'GBPNZD', 'EURUSD', 'GBPUSD', 'USDJPY']
FRAMES = {'1m': '5d', '30m': '60d', '1h': '700d', '1d': '10y'}


def load_data(pair, interval, period):
    df = yf.download(pair + '=X', interval=interval, period=period, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()


def add_features(df):
    c = df['Close']
    f = pd.DataFrame(index=df.index)
    f['sma20'] = c / c.rolling(20).mean() - 1
    d = c.diff()
    up = d.clip(lower=0).rolling(14).mean()
    dn = (-d.clip(upper=0)).rolling(14).mean()
    f['rsi14'] = 100 - 100 / (1 + up / (dn + 1e-12))
    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    sig = macd.ewm(span=9).mean()
    f['macd'] = macd / c
    f['macd_hist'] = (macd - sig) / c
    return f


def analyse(pair, interval):
    df = load_data(pair, interval, FRAMES[interval])
    if len(df) < 200:
        return None
    X = add_features(df)
    y = (df['Close'].shift(-1) > df['Close']).astype(int)
    live = X.iloc[[-1]].fillna(0)
    data = X.assign(y=y).iloc[:-1].dropna()
    cut = int(len(data) * 0.8)
    train, test = data.iloc[:cut], data.iloc[cut:]
    m = GradientBoostingClassifier(n_estimators=100, max_depth=2)
    m.fit(train.drop(columns='y'), train['y'])
    acc = (m.predict(test.drop(columns='y')) == test['y']).mean()
    p_up = m.predict_proba(live)[0][1]
    return p_up, acc, len(test)


st.title('Candle Bias Meter')
pair = st.selectbox('Pair', PAIRS)
tf = st.selectbox('Timeframe', list(FRAMES.keys()), index=2)

if st.button('Analyse now'):
    res = analyse(pair, tf)
    if res is None:
        st.warning('Not enough data for this pair and timeframe.')
    else:
        p_up, acc, n = res
        st.metric('Signal', 'UP' if p_up >= 0.5 else 'DOWN',
                  f'{max(p_up, 1 - p_up) * 100:.0f}% model confidence')
        st.metric('Honest test accuracy', f'{acc * 100:.1f}%', f'on {n} unseen candles')
        if acc < 0.55 or max(p_up, 1 - p_up) < 0.58:
            st.info('NO TRADE: the signal is weak, close to a coin flip.')
        st.caption('Trust the honest test accuracy, not the confidence.')

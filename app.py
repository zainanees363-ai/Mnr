
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier

PAIRS = [
    'NZDJPY', 'USDBRL', 'USDINR', 'AUDNZD', 'CADCHF',
    'USDPHP', 'USDCAD', 'USDCHF', 'AUDCHF', 'GBPNZD',
    'GBPUSD', 'USDJPY', 'AUDUSD', 'NZDUSD'
]

FRAMES = {
    '1m': '5d',
    '30m': '60d',
    '1h': '700d',
    '1d': '10y'
}

def load_data(pair, interval, period):
    df = yf.download(f'{pair}=X', interval=interval, period=period, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()

def add_features(df):
    f = df.copy()
    f['sma20'] = c = f['Close'].rolling(20).mean()
    f['diff'] = c.diff()
    f['up'] = np.clip(f['diff'], 0, None).rolling(14).mean()
    f['dn'] = np.clip(-f['diff'], 0, None).rolling(14).mean()
    rsi = 100 - (100 / (1 + (f['up'] / (f['dn'] + 1e-12))))
    
    exp1 = f['Close'].ewm(span=12, adjust=False).mean()
    exp2 = f['Close'].ewm(span=26, adjust=False).mean()
    macd = exp1 - exp2
    signal = macd.ewm(span=9, adjust=False).mean()
    f['macd_hist'] = (macd - signal) / f['Close'].std()
    
    f['rsi'] = rsi.ewm(span=9).mean()
    f['y'] = (f['sma20'].shift(-1).sum(axis=1) > 0).astype(int)
    return f.dropna()

def analyse(pair, tf):
    df = load_data(pair, tf, FRAMES[tf])
    if len(df) < 30: return None
    
    f = add_features(df)
    train, test = f.iloc[:int(len(f)*0.8)], f.iloc[int(len(f)*0.8):]
    
    m = GradientBoostingClassifier(n_estimators=100, max_depth=3)
    m.fit(train.drop(columns='y'), train['y'])
    
    acc = (m.predict(test.drop(columns='y')) == test['y']).mean()
    live = f.drop(columns='y').tail(1)
    p_up = m.predict_proba(live)[0][1]
    return p_up, acc, len(test)

st.title('Candle Bias Meter')
pair = st.selectbox('Pair', PAIRS)
tf = st.selectbox('Timeframe', list(FRAMES.keys()))

if st.button('Analyse now'):
    res = analyse(pair, tf)
    if res is None:
        st.warning('Not enough data for this pair and timeframe.')
    else:
        p_up, acc, n = res
        st.metric('Signal', 'UP' if p_up >= 0.5 else 'DOWN', f'{max(p_up, 1 - p_up) * 100:.0f}% model confidence')
        st.metric('Honest test accuracy', f'{acc * 100:.1f}% on {n} unseen candles')
        if acc < 0.55 or max(p_up, 1 - p_up) < 0.58:
            st.info('NO TRADE: The signal is weak, close to a coin toss.')
            st.caption('Trust the honest test accuracy, not the confidence.')


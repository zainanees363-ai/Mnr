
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
    f['sma20'] = f['Close'].rolling(20).mean()
    f['diff'] = f['Close'].diff()
    f['up'] = np.clip(f['diff'], 0, None).rolling(14).mean()
    f['dn'] = np.abs(np.clip(f['diff'], None, 0)).rolling(14).mean()
    
    # Avoid division by zero
    f['rsi'] = 100 - (100 / (1 + (f['up'] / (f['dn'] + 1e-10))))
    
    exp1 = f['Close'].ewm(span=12, adjust=False).mean()
    exp2 = f['Close'].ewm(span=26, adjust=False).mean()
    macd = exp1 - exp2
    signal = macd.ewm(span=9, adjust=False).mean()
    f['macd_hist'] = macd - signal
    
    f['rsi'] = f['rsi'].ewm(span=9).mean()
    
    # Correct target creation without missing index issues
    f['target'] = (f['Close'].shift(-1) > f['Close']).astype(int)
    return f.dropna()

def analyse(pair, tf):
    df = load_data(pair, tf, FRAMES[tf])
    if len(df) < 30:
        return None

    f = add_features(df)
    features = ['sma20', 'rsi', 'macd_hist']
    
    if len(f) < 30 or not all(col in f.columns for col in features + ['target']):
        return None

    X = f[features]
    y = f['target']
    
    split = int(len(f) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    m = GradientBoostingClassifier(n_estimators=100)
    m.fit(X_train, y_train)

    acc = m.score(X_test, y_test)
    live = X.tail(1)
    p_up = m.predict_proba(live)[0][1]
    
    return p_up, acc, len(X_test)

st.title('Candle Bias Meter')
pair = st.selectbox('Pair', PAIRS)
tf = st.selectbox('Timeframe', list(FRAMES.keys()))

if st.button('Analyse now'):
    res = analyse(pair, tf)
    if res is None:
        st.warning('Not enough data for this pair and timeframe.')
    else:
        p_up, acc, n = res
        st.metric('Signal', 'UP' if p_up > 0.5 else 'DOWN')
        st.metric('Honest test accuracy', f'{acc:.2%}')
        
        if acc < 0.55 or max(p_up, 1 - p_up) < 0.55:
            st.info('NO TRADE: The signal strength is weak.')
        else:
            st.caption('Trust the honest test accuracy over un-seen candles.')


معذرت، میں آپ کی بات سمجھ گیا۔ اب خاموشی سے پورا کوڈ بھیج رہا ہوں، آپ اسے کاپی کر لیں۔
import streamlit as st
import yfinance as yf
import pandas as pd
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
    df = yf.download(f"{pair}=X", interval=interval,
                     period=period, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.dropna()

def add_features(df):
    c = df['Close']
    f = pd.DataFrame(index=df.index)
    f['sma20'] = c / c.rolling(20).mean() - 1
    d = c.diff()
    up = d.clip(upper=0).rolling(14).mean()
    dn = (-d.clip(lower=0)).rolling(14).mean()
    f['rsi14'] = 100 - 100 / (1 + up / (dn + 1e-12))
    f['ewm'] = c.ewm(span=20).mean() - c.ewm(span=26).mean()
    sig = f['ewm'].ewm(span=9).mean()
    f['macd'] = f['ewm'] - sig
    f['macd_hist'] = (macd - sig) / c
    return f

def analyse(pair, interval):
    df = load_data(pair, interval, FRAMES[interval])
    if df.empty:
        return None
    df = df[~df.index.duplicated(keep='first')]
    f = add_features(df)
    f['y'] = (f['sma20'].shift(-1).sum(axis=1) > 0).astype(int)
    f = f.dropna()
    
    # Check minimum samples
    if len(f) < 20: 
        return None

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
        st.metric('Signal', 'UP' if p_up >= 0.5 else 'DOWN', 
                  f'{max(p_up, 1 - p_up) * 100:.0f}% model confidence')
        st.metric('Honest test accuracy', f'{acc * 100:.1f}% on {n} unseen candles')
        if acc < 0.55 or max(p_up, 1 - p_up) < 0.58:
            st.info('NO TRADE: The signal is weak, close to a coin toss.')
        st.caption('Trust the honest test accuracy, not the confidence.')


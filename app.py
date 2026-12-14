یہ رہا کوڈ۔ آپ اسے آسانی سے کاپی کر لیں۔```python
import streamlit as st
import yfinance as yf
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
PAIRS = [
'NZDJPY', 'USDBRL', 'USDINR', 'AUDNZD', 'CADCHF', 'EURJPY',
'USDPHP', 'USDCAD', 'USDCHF', 'AUDCHF', 'GBPNZD', 'EURUSD',
'GBPUSD', 'USDJPY', 'AUDUSD', 'NZDUSD'
]
FRAMES = {
'1m': '5d',
'30m': '60d',
'1h': '700d',
'1d': '10y'
}
def load_data(pair, interval, period):
df = yf.download(f"{pair}=X", interval=interval, period=period, progress=False)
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


import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, r2_score
import seaborn as sns

# --- PARAMETERS ---
SYMBOL = "HDB"
TEST_SIZE = 0.2
RANDOM_STATE = 42

# --- DATA LOADING ---
ticker = yf.Ticker(SYMBOL)
df = ticker.history(period="15y")

# --- DATA PREPROCESSING ---
df.index = pd.to_datetime(df.index)

# Calculate returns and log returns
df['Return'] = df['Close'].pct_change()
df['Log_Return'] = np.log(df['Close'] / df['Close'].shift(1))

# Moving averages and exponential moving averages
df['MA5'] = df['Close'].rolling(window=5).mean()
df['MA10'] = df['Close'].rolling(window=10).mean()
df['MA20'] = df['Close'].rolling(window=20).mean()
df['MA50'] = df['Close'].rolling(window=50).mean()
df['EMA12'] = df['Close'].ewm(span=12).mean()
df['EMA26'] = df['Close'].ewm(span=26).mean()

# Price ratios
df['Price_MA5_Ratio'] = df['Close'] / df['MA5']
df['Price_MA20_Ratio'] = df['Close'] / df['MA20']

# Relative Strength Index (RSI)
def calculate_rsi(prices, window=14):
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

df['RSI'] = calculate_rsi(df['Close'])

# Volatility features
df['Volatility'] = df['Return'].rolling(window=10).std()
df['Volatility_20'] = df['Return'].rolling(window=20).std()

# MACD calculation
df['MACD'] = df['EMA12'] - df['EMA26']
df['MACD_Signal'] = df['MACD'].ewm(span=9).mean()
df['MACD_Hist'] = df['MACD'] - df['MACD_Signal']

# Bollinger Bands
df['BB_Middle'] = df['Close'].rolling(window=20).mean()
df['BB_Std'] = df['Close'].rolling(window=20).std()
df['BB_Upper'] = df['BB_Middle'] + (df['BB_Std'] * 2)
df['BB_Lower'] = df['BB_Middle'] - (df['BB_Std'] * 2)
df['BB_Position'] = (df['Close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])
df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']

# Volume features (if volume data available)
if 'Volume' in df.columns:
    df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
    df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
    # Simple OBV calculation
    df['OBV'] = (np.sign(df['Close'].diff()) * df['Volume']).fillna(0).cumsum()

# Price momentum (Rate of Change)
df['ROC_5'] = df['Close'].pct_change(periods=5) * 100
df['ROC_10'] = df['Close'].pct_change(periods=10) * 100

# High-Low features (if available)
if 'High' in df.columns and 'Low' in df.columns:
    # True Range calculation
    tr1 = df['High'] - df['Low']
    tr2 = abs(df['High'] - df['Close'].shift())
    tr3 = abs(df['Low'] - df['Close'].shift())
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['ATR'] = true_range.rolling(window=14).mean()
    df['Price_Range'] = (df['High'] - df['Low']) / df['Close']

# Statistical features
df['Price_ZScore'] = (df['Close'] - df['Close'].rolling(20).mean()) / df['Close'].rolling(20).std()
df['Return_Skew'] = df['Return'].rolling(20).skew()
df['Return_Kurt'] = df['Return'].rolling(20).kurt()

# Rolling min/max features
df['High_20'] = df['Close'].rolling(20).max()
df['Low_20'] = df['Close'].rolling(20).min()
df['Price_Position'] = (df['Close'] - df['Low_20']) / (df['High_20'] - df['Low_20'])

# Stochastic Oscillator (if High/Low available)
if 'High' in df.columns and 'Low' in df.columns:
    df['Stoch_K'] = ((df['Close'] - df['Low'].rolling(14).min()) / 
                     (df['High'].rolling(14).max() - df['Low'].rolling(14).min())) * 100
    df['Stoch_D'] = df['Stoch_K'].rolling(3).mean()

# Lag features
df['Close_Lag1'] = df['Close'].shift(1)
df['Close_Lag2'] = df['Close'].shift(2)
df['Return_Lag1'] = df['Return'].shift(1)
df['Volatility_Lag1'] = df['Volatility'].shift(1)

# Time-based features
df['Day_of_Week'] = df.index.dayofweek
df['Month'] = df.index.month
df['Quarter'] = df.index.quarter
df['Is_Month_End'] = df.index.is_month_end.astype(int)

# Trend features
df['Trend_5'] = np.where(df['Close'] > df['MA5'], 1, 0)
df['Trend_20'] = np.where(df['Close'] > df['MA20'], 1, 0)
df['MA_Cross'] = np.where(df['MA5'] > df['MA20'], 1, 0)
df['Price_Above_BB'] = np.where(df['Close'] > df['BB_Upper'], 1, 0)
df['Price_Below_BB'] = np.where(df['Close'] < df['BB_Lower'], 1, 0)

# Momentum features
df['Returns_2D'] = df['Close'].pct_change(periods=2)
df['Returns_5D'] = df['Close'].pct_change(periods=5)
df['Returns_10D'] = df['Close'].pct_change(periods=10)

df = df.dropna()

features = [
    'Close', 'Return', 'Log_Return',
    'MA5', 'MA10', 'MA20', 'MA50',
    'Price_MA5_Ratio', 'Price_MA20_Ratio',
    'Volatility', 'Volatility_20',
    'RSI', 'MACD', 'MACD_Signal', 'MACD_Hist',
    'BB_Position', 'BB_Width',
    'ROC_5', 'ROC_10',
    'Price_ZScore', 'Return_Skew', 'Return_Kurt',
    'Price_Position',
    'Close_Lag1', 'Close_Lag2', 'Return_Lag1', 'Volatility_Lag1',
    'Day_of_Week', 'Month', 'Quarter', 'Is_Month_End',
    'Trend_5', 'Trend_20', 'MA_Cross',
    'Price_Above_BB', 'Price_Below_BB',
    'Returns_2D', 'Returns_5D', 'Returns_10D',
    'Volume_Ratio', 'OBV',
    'ATR', 'Price_Range', 'Stoch_K', 'Stoch_D'
]

target = 'Close'


# --- Closing Price Visualization ---
plt.style.use('seaborn-darkgrid')
plt.figure(figsize=(20,6))
plt.plot(df.index, df['Close'], lw=2)
plt.xlabel("date")
plt.xlabel("date", fontsize=16)
plt.ylabel("Close price (USD)", fontsize=16)
plt.title(f"{SYMBOL} Closing value", fontsize=16);

# --- DATA SPLIT ---
split_date = df.index[int(len(df) * 0.8)]
train_data = df[df.index <= split_date]
test_data = df[df.index > split_date]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(25, 6))

ax1.plot(train_data.index, train_data['Close'], lw=2)
ax1.set_xlabel("date", fontsize=16)
ax1.set_ylabel("Close price", fontsize=16)
ax1.set_title("Training data", fontsize=16)

ax2.plot(test_data.index, test_data['Close'], c='orange', lw=2)
ax2.set_xlabel("date", fontsize=16)
ax2.set_ylabel("Close price", fontsize=16)
ax2.set_title("Test data", fontsize=16);

# --- SCALING ---

# Prepare X_train, X_test, y_train, y_test from train_data and test_data
X_train = train_data[features]
X_test = test_data[features]
y_train = train_data[target]
y_test = test_data[target]

scaler_X = MinMaxScaler()
scaler_y = MinMaxScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1))

# --- LSTM ---

SEQ_LEN = 30

def create_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len])
    return np.array(Xs), np.array(ys)

X_lstm, y_lstm = create_sequences(X_train_scaled, y_train_scaled, SEQ_LEN)
X_test_lstm, y_test_lstm = create_sequences(X_test_scaled, y_test_scaled, SEQ_LEN)

lstm = Sequential([
    LSTM(50, return_sequences=True, input_shape=(SEQ_LEN, X_train_scaled.shape[1])),
    Dropout(0.2),
    LSTM(50, return_sequences=False),
    Dropout(0.2),
    Dense(25),
    Dense(1)
])
lstm.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
lstm.fit(X_lstm, y_lstm, epochs=50, batch_size=16, verbose=0)
lstm_pred = scaler_y.inverse_transform(lstm.predict(X_test_lstm))

# --- NEURAL NETWORK ---
nn = Sequential([
    Dense(64, activation='relu', input_shape=(X_train_scaled.shape[1],)),
    Dense(32, activation='relu'),
    Dense(1)
])

nn.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
nn.fit(X_train_scaled, y_train_scaled, epochs=50, batch_size=16, verbose=0)
nn_pred = scaler_y.inverse_transform(nn.predict(X_test_scaled))

# --- EVALUATION ---
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

# Neural Network Evaluation
nn_mae = mean_absolute_error(y_test, nn_pred)
nn_r2 = r2_score(y_test, nn_pred)

# LSTM Evaluation
y_test_lstm_aligned = y_test.iloc[SEQ_LEN:]
lstm_mae = mean_absolute_error(y_test_lstm_aligned, lstm_pred)
lstm_r2 = r2_score(y_test_lstm_aligned, lstm_pred)

stats = pd.DataFrame({
    "RMSE": [rmse(y_test, nn_pred), rmse(y_test_lstm_aligned, lstm_pred)],
    "MAE": [nn_mae, lstm_mae],
    "R2": [nn_r2, lstm_r2],
    "MSE": [mean_squared_error(y_test, nn_pred), mean_squared_error(y_test_lstm_aligned, lstm_pred)],
}, index=["Neural Network", "LSTM"])

print(stats)

# --- PLOT NN ---
plt.figure(figsize=(12,6))
plt.plot(y_test.index, y_test.values, label='Actual test data', color='black')
plt.plot(y_test.index, nn_pred, label='Neural Network')
plt.legend(loc="lower right")
plt.title(f"{SYMBOL} Close Price Prediction Comparison")
plt.xlabel("Date")
plt.ylabel("Price")
plt.show()


# --- PLOT LSTM ---

plt.figure(figsize=(12,6))
plt.plot(y_test_lstm_aligned.index, y_test_lstm_aligned.values, label='Actual test data', color='orange')
plt.plot(y_test_lstm_aligned.index, lstm_pred, label='LSTM', c='red')
plt.legend(loc="lower right")
plt.title(f"{SYMBOL} Close Price Prediction Comparison")
plt.xlabel("Date")
plt.ylabel("Price")
plt.show()
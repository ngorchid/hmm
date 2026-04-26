import pickle
import yaml
import pandas as pd
import  numpy as np
import smtplib
from email.mime.text import MIMEText
import os
import logging
from ib_insync import *


def load_best_strategy_name(ticker):
    with open('best_strategy_'+ticker+'.txt', 'r') as f:
        return f.read().strip()

def load_config(path: str):
    with open(path, 'r') as file:
        return yaml.safe_load(file)



# Save model to file
def save_model(model, filepath):
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)

# Load model from file
def load_model_backtest(filepath):
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    return model


def calculate_moving_average(data, window):
    """
    Calculate the moving average for a given window.
    """
    return data['close'].rolling(window=window).mean()

def calculate_standard_deviation(data, window):
    """
    Calculate the rolling standard deviation for a given window.
    """
    return data['close'].rolling(window=window).std()


def compute_price_features(df: pd.DataFrame) -> np.ndarray:
    """
    Computes enhanced features based on price action.
    Assumes df has a 'close' column.
    Returns a NumPy array of shape (n_samples, n_features)
    """
    df = df.copy()
    df['log_price'] = np.log(df['close'])
    df['returns'] = df['log_price'].diff()
    df['momentum_5'] = df['log_price'].diff(5)
    df['momentum_10'] = df['log_price'].diff(10)
    df['vol_10'] = df['returns'].rolling(10).std()

    # Price percentile in 20-day window
    rolling_min = df['close'].rolling(20).min()
    rolling_max = df['close'].rolling(20).max()
    df['price_percentile_20'] = (df['close'] - rolling_min) / (rolling_max - rolling_min)

    # Z-score of price relative to 20-day SMA
    sma_20 = df['close'].rolling(20).mean()
    std_20 = df['close'].rolling(20).std()
    df['z_score_20'] = (df['close'] - sma_20) / std_20.replace(0, np.nan)

    df = df.dropna()

    return df[['returns', 'momentum_5', 'momentum_10', 'vol_10', 'price_percentile_20', 'z_score_20']].values


def compute_vol_features(df: pd.DataFrame) -> np.ndarray:
    """
    Computes rolling volatility indicators.
    Assumes df has a 'close' column.
    """
    df = df.copy()
    #df.columns = df.columns.str.lower()
    try:
        df.columns = pd.MultiIndex.from_tuples(
            [(str(level0).lower(), level1) for level0, level1 in df.columns]
        )
    except:
        pass
    df['log_price'] = np.log(df['close'])
    df['returns'] = df['log_price'].diff()
    df['vol_5d'] = df['returns'].rolling(5).std()
    df['vol_10d'] = df['returns'].rolling(10).std()
    df['vol_change_5d'] = df['vol_10d'].pct_change(periods=5)

    # Percentile of vol in a 20-day rolling window
    rolling_min = df['vol_10d'].rolling(20).min()
    rolling_max = df['vol_10d'].rolling(20).max()
    df['vol_percentile_20d'] = (df['vol_10d'] - rolling_min) / (rolling_max - rolling_min).replace(0, np.nan)

    # Average of absolute returns over 5 days
    df['abs_return_5d_avg'] = df['returns'].abs().rolling(5).mean()

    df = df.dropna()

    return df[['vol_5d', 'vol_10d', 'vol_change_5d', 'vol_percentile_20d', 'abs_return_5d_avg']].values


def compute_zscore(series: pd.Series, window: int = 20) -> pd.Series:
    """
    Computes the rolling z-score of a series.
    """
    mean = series.rolling(window=window).mean()
    std = series.rolling(window=window).std()
    zscore = (series - mean) / std.replace(0, np.nan)
    return zscore

def should_act_on_state(state_sequence, current_index, min_duration=2):
    """Returns True if the current state has persisted for at least `min_duration` steps."""
    if current_index < min_duration - 1:
        return False  # Not enough history to evaluate
    current_state = state_sequence[current_index]
    for i in range(1, min_duration):
        if state_sequence[current_index - i] != current_state:
            return False
    return True

def should_act_on_strategy(strategy_history, current_t, min_duration=2):
    if current_t < min_duration:
        return False
    recent_strategies = strategy_history[current_t - min_duration : current_t]
    return all(s == strategy_history[current_t - 1] for s in recent_strategies)



def compute_volatility_scaler(returns, lookback=20, floor=0.01, cap=1.0):
    """Returns a scaling factor inversely proportional to recent volatility, capped at 1."""
    if isinstance(returns, np.ndarray):
        returns = pd.Series(returns)
    rolling_vol = returns.rolling(lookback).std()
    if isinstance(rolling_vol, pd.DataFrame):
        latest_vol = rolling_vol.iloc[-1][0]
    else:
        latest_vol = rolling_vol.iloc[-1]
    scaler = 1.0 / max(latest_vol, floor)
    return min(scaler, cap)


def certainty_scaling(certainty, threshold):
    if certainty < threshold:
        return 0.0  # no trade below threshold

    # Normalize certainty into [0, 1] scale above threshold
    norm_c = (certainty - threshold) / (1 - threshold)

    # Use a quadratic function that maps:
    # norm_c = 0 → 0.5
    # norm_c = 0.5 → 1.0
    # norm_c = 1 → 2.0
    scale = 1.0 + 2.0 * (norm_c - 0.5)**2

    return 0.5 * scale

def send_email_notification(subject, message, to_email):
    from_email = os.getenv("EMAIL_USER")
    password = os.getenv("EMAIL_PASS")

    msg = MIMEText(message)
    msg["Subject"] = subject
    msg["From"] = from_email
    msg["To"] = to_email

    try:
        with smtplib.SMTP("smtp.gmail.com", 587) as server:
            server.starttls()
            server.login(from_email, password)
            server.send_message(msg)
            logging.info("Email sent.")
    except Exception as e:
        logging.error(f"Email send failed: {e}")



def download_forex_pair(ib, base, quote, duration='30 D', bar_size='1 hour'):
    contract = Forex(base + quote)
    bars = ib.reqHistoricalData(
        contract,
        endDateTime='',
        durationStr=duration,
        barSizeSetting=bar_size,
        whatToShow='MIDPOINT',
        useRTH=False,
        formatDate=1
    )
    df = util.df(bars)
    df['pair'] = f"{base}{quote}"
    return df

def get_daily_vol(prices: pd.Series, span: int = 100) -> pd.Series:
    """
    Compute exponentially weighted daily volatility.
    :param prices: Series of prices (must be sorted by datetime index)
    :param span: Span for EWMA
    :return: Series of volatility estimates
    """
    log_returns = np.log(prices).diff()
    daily_vol = log_returns.ewm(span=span).std()
    return daily_vol

def get_event_timestamps(df, step=6):
    """
    Sample event timestamps every `step` bars.
    """
    return df.iloc[::step]['date'].tolist()


def apply_triple_barrier(event_time, price_series, vol_series, pt_mult, sl_mult, horizon):
    """
    Apply triple barrier labeling for a single event.
    Returns label: 1 (pt), -1 (sl), 0 (time) and the end_time.
    """
    index = price_series.index
    if event_time not in price_series.index:
        return None, None

    t0 = event_time
    p0 = price_series.loc[t0]
    vol = vol_series.loc[t0]

    pt_level = p0 + pt_mult * vol
    sl_level = p0 - sl_mult * vol

    t_end = price_series.index.searchsorted(t0) + horizon
    t_end = min(t_end, len(price_series) - 1)
    future_prices = price_series.iloc[price_series.index.searchsorted(t0):t_end+1]

    for t in future_prices.index:
        p = price_series.loc[t]
        if p >= pt_level:
            return 1, t
        elif p <= sl_level:
            return -1, t

    return 0, future_prices.index[-1]  # time barrier hit

# Naive placeholder: alternate long/short side for each pair
def generate_sides(events_df):
    sides = []
    for _, group in events_df.groupby('pair'):
        pair_sides = [1 if i % 2 == 0 else -1 for i in range(len(group))]
        sides.extend(pair_sides)
    return sides


def get_features(df, windows=[3, 6, 12]):
    """
    Compute rolling features for a single pair DataFrame.
    Assumes df is sorted by datetime and indexed by date.
    """
    df_feat = df.copy()

    # Log returns
    df_feat['log_return'] = np.log(df_feat['close']).diff()

    # Momentum features
    for w in windows:
        df_feat[f'ret_{w}'] = df_feat['close'].pct_change(w)

    # Volatility features
    for w in windows:
        df_feat[f'vol_{w}'] = df_feat['log_return'].rolling(window=w).std()

    # Z-score (price relative to moving average)
    for w in windows:
        ma = df_feat['close'].rolling(window=w).mean()
        std = df_feat['close'].rolling(window=w).std()
        df_feat[f'z_{w}'] = (df_feat['close'] - ma) / std.replace(0, np.nan)

    return df_feat

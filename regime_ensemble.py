import numpy as np
import logging
from hmmlearn.hmm import GaussianHMM
from datetime import datetime
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from functions import should_act_on_state, compute_volatility_scaler, should_act_on_strategy, certainty_scaling

POSITIONS_FILE = Path("positions.json")


def load_positions():
    if POSITIONS_FILE.exists():
        with open(POSITIONS_FILE, "r") as f:
            return json.load(f)
    return {}


def save_positions(positions):
    with open(POSITIONS_FILE, "w") as f:
        json.dump(positions, f, indent=4)


def update_position(symbol, position_data):
    positions = load_positions()
    positions[symbol] = position_data
    save_positions(positions)


def clear_position(symbol):
    positions = load_positions()
    if symbol in positions:
        del positions[symbol]
        save_positions(positions)


def get_position(symbol):
    return load_positions().get(symbol)


class RegimeHMM:
    def __init__(self, min_states=2, max_states=5, covariance_type='full', n_iter=1000):
        self.min_states = min_states
        self.max_states = max_states
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.model = None
        self.state_mapping = {}

    def fit(self, features):
        best_bic = np.inf
        best_model = None
        #print("minimum ", self.min_states)
        #print("maximum ", self.max_states)
        for n in range(self.min_states, self.max_states + 1):
            try:
                model = GaussianHMM(n_components=n, covariance_type=self.covariance_type, n_iter=self.n_iter)
                model.fit(features)
                bic = self._compute_bic(model, features)
                if bic < best_bic:
                    best_bic = bic
                    best_model = model
            except Exception as e:
                logging.warning(f"HMM fitting failed for n={n}: {e}")
                continue
        if best_model is None:
            raise RuntimeError("No valid HMM model could be fitted.")
        self.model = best_model
        self._assign_state_labels()

    def predict(self, features):
        return self.model.predict(features)

    def predict_proba(self, features):
        return self.model.predict_proba(features)

    def _compute_bic(self, model, data):
        log_likelihood = model.score(data)
        n_params = model.n_components * model.means_.shape[1] + model.n_components - 1
        n_obs = len(data)
        return -2 * log_likelihood + n_params * np.log(n_obs)

    def _assign_state_labels(self):
        """
        Assign dynamic labels to states based on mean of the fitted means.
        """
        means = self.model.means_.mean(axis=1)
        sorted_idx = np.argsort(means)
        n_states = len(means)

        if n_states == 2:
            labels = ['low', 'high']
        elif n_states == 3:
            labels = ['low', 'medium', 'high']
        else:
            labels = [f'level_{i}' for i in range(n_states)]

        self.state_mapping = {state: labels[i] for i, state in enumerate(sorted_idx)}

    def get_state_label(self, state):
        return self.state_mapping.get(state, 'unknown')


#def select_strategy(price_label, vol_label):
#    if price_label == 'low' and vol_label == 'low':
#        return 'mean_reversion'
#    elif price_label == 'high' and vol_label in ['medium', 'high']:
#        return 'trend_following'
#    else:
#        return 'none'


def compute_certainty(price_hmm, vol_hmm, price_features, vol_features):
    price_state = price_hmm.predict(price_features)[0]
    price_post = price_hmm.predict_proba(price_features)[0]
    price_certainty = price_post[price_state]

    vol_state = vol_hmm.predict(vol_features)[0]
    vol_post = vol_hmm.predict_proba(vol_features)[0]
    vol_certainty = vol_post[vol_state]

    combined_certainty = price_certainty * vol_certainty
    return price_state, vol_state, price_certainty, vol_certainty, combined_certainty


def backtest_with_sizing(symbol, prices, zscores, price_hmm, vol_hmm, price_features, vol_features,
                         base_size=1.0, kelly_fraction=0.25, transaction_cost_pct=0.0001):
    n = len(prices)
    initial_cash = 10000
    max_kelly_cap = 2.0
    certainty_threshold = 0.3

    # Assign state labels dynamically for price and volatility HMMs
    price_hmm.state_mapping = assign_state_labels(price_hmm.model)
    vol_hmm.state_mapping = assign_state_labels(vol_hmm.model)
    price_df  = pd.DataFrame(prices)
    price_series = price_df.squeeze()
    returns = price_df.pct_change().dropna()
    lookback = 15

    returns_fixed = []
    returns_kelly = []
    trade_returns = []

    equity = [initial_cash]
    cash_history = [initial_cash]
    position = 0.0       # position to carry into the next bar (set at close of bar t)
    prev_position = 0.0  # position that was active during bar t (set at close of bar t-1)
    size_kelly = 0.0
    signal_history = []
    buy_signals = []
    sell_signals = []
    position_history = []
    regime_history = []
    strategy_history = []
    size_kelly_history = []
    vol_scaler_history = []
    certainty_history = []
    zscore_history = []

    for t in range(1, n):
        price_now = price_series.iloc[t]
        price_prev = price_series.iloc[t - 1]
        ret = (price_now - price_prev) / price_prev

        # P&L: apply bar t's return to the position set at bar t-1 close (no look-ahead)
        ret_adjusted = prev_position * ret
        if prev_position != 0.0:
            trade_returns.append(ret_adjusted)

        if t > lookback:
            vol_scaler = compute_volatility_scaler(returns)
            window_price_features = price_features[t - lookback + 1: t + 1]
            window_vol_features = vol_features[t - lookback + 1: t + 1]
        else:
            vol_scaler = 1.0
            window_price_features = price_features[: t + 1]
            window_vol_features = vol_features[: t + 1]

        # Predict states and posterior probabilities
        price_probs = price_hmm.predict_proba(window_price_features)[-1]
        vol_probs = vol_hmm.predict_proba(window_vol_features)[-1]

        price_state = np.argmax(price_probs)
        vol_state = np.argmax(vol_probs)

        price_certainty = price_probs[price_state]
        vol_certainty = vol_probs[vol_state]

        combined_certainty = price_certainty * vol_certainty

        price_label = price_hmm.state_mapping[price_state]
        vol_label = vol_hmm.state_mapping[vol_state]
        regime_history.append(f"P: {price_label} | V: {vol_label}")

        if symbol in ['SPY', 'USDJPY', 'EXSA.DE']:
            if price_label in ['low', 'level_0', 'level_1'] and vol_label in ['low', 'level_0', 'level_1', 'medium']:
                strategy = 'mean_reversion'
            elif price_label in ['high', 'medium', 'level_2', 'level_3', 'level_4']:
                strategy = 'trend_following'
            else:
                strategy = None
        elif symbol in ['GBPUSD']:
            if price_label in ['low', 'level_0'] and vol_label in ['low', 'level_0', 'level_1', 'medium']:
                strategy = 'mean_reversion'
            elif price_label in ['high', 'medium', 'level_1', 'level_2', 'level_3', 'level_4']:
                strategy = 'trend_following'
            else:
                strategy = None
        elif symbol in ['EURUSD', 'USDCHF']:
            if price_label in ['low', 'level_0', 'level_1'] and vol_label in ['low', 'level_0', 'level_1', 'medium', 'level_2']:
                strategy = 'mean_reversion'
            elif price_label in ['high', 'medium', 'level_2', 'level_3', 'level_4']:
                strategy = 'trend_following'
            else:
                strategy = None

        # Generate signal — this determines the position to hold from bar t+1 onwards
        signal = None
        if strategy == 'mean_reversion':
            if zscores[t] < -1.5:
                signal = 'long'
            elif zscores[t] > 1.5 and symbol != 'SPY':
                signal = 'short'
        elif strategy == 'trend_following':
            if zscores[t] > 1.5:
                signal = 'long'
            elif zscores[t] < -1.5:
                signal = 'short'

        # Mean reversion exit at z=0: don't wait for opposite threshold
        if strategy == 'mean_reversion' and signal is None:
            if prev_position > 0 and zscores[t] >= 0:
                signal = 'exit'
            elif prev_position < 0 and zscores[t] <= 0:
                signal = 'exit'

        signal_history.append(signal or 'none')
        strategy_history.append(strategy or 'none')
        zscore_history.append(zscores[t])

        # Determine position to carry into the next bar
        if signal == 'exit':
            position = 0.0
            size_kelly = 0.0
            vol_scaler = 0.0
        elif signal and (combined_certainty >= certainty_threshold):
            # Kelly sizing — exponentially weighted, min 50 trades, window 100
            min_kelly_trades = 50
            kelly_window = 100
            kelly_ewm_decay = 0.94
            kelly_floor = 0.5
            if len(trade_returns) >= min_kelly_trades:
                hist_returns = np.array(trade_returns[-kelly_window:])
                n = len(hist_returns)
                weights = np.array([kelly_ewm_decay ** (n - 1 - i) for i in range(n)])
                weights /= weights.sum()
                exp_mean = np.dot(weights, hist_returns)
                exp_var = np.dot(weights, (hist_returns - exp_mean) ** 2)
                exp_std = np.sqrt(exp_var)
                if exp_std > 0:
                    kelly_factor = exp_mean / (exp_std ** 2)
                    size_kelly = base_size * kelly_fraction * max(min(kelly_factor, max_kelly_cap), kelly_floor)
                else:
                    size_kelly = base_size * kelly_fraction
            else:
                size_kelly = base_size * kelly_fraction

            if signal == 'long':
                position = size_kelly * vol_scaler
                buy_signals.append((t, price_now))
            elif signal == 'short':
                position = -size_kelly * vol_scaler
                sell_signals.append((t, price_now))
        elif combined_certainty < certainty_threshold:
            position = prev_position  # low certainty — keep existing position
        else:
            position = 0.0  # no signal, high certainty — flat
            size_kelly = 0.0
            vol_scaler = 0.0

        # Deduct transaction cost when position changes (spread + commission)
        trade_cost = abs(position - prev_position) * transaction_cost_pct
        ret_adjusted -= trade_cost

        returns_kelly.append(ret_adjusted)
        returns_fixed.append(ret * base_size)

        equity.append(equity[-1] * (1 + ret_adjusted))
        cash = equity[-1] - (position * price_now)
        cash_history.append(cash)
        position_history.append(position)
        size_kelly_history.append(size_kelly)
        vol_scaler_history.append(vol_scaler)
        certainty_history.append(combined_certainty)

        prev_position = position  # carry forward to next iteration


    results_df = pd.DataFrame({
        'price': price_series.iloc[1:].values,
        'equity': equity[1:],
        'cash': cash_history[1:],
        'position': position_history,
        'size_kelly': size_kelly_history,
        'vol_scaler': vol_scaler_history,
        'certainty': certainty_history,
        'regime': regime_history,
        'signal': signal_history,
        'zscore': zscore_history,
        'strategy': strategy_history
    })

    # --- Visualization ---
    fig, axs = plt.subplots(3, 1, figsize=(14, 12), sharex=True)

    axs[0].plot(results_df['price'].values, label='Price', color='black')
    if buy_signals:
        buy_x, buy_y = zip(*buy_signals)
        axs[0].scatter(buy_x, buy_y, marker='^', color='green', label='Buy Signal', zorder=5)
    if sell_signals:
        sell_x, sell_y = zip(*sell_signals)
        axs[0].scatter(sell_x, sell_y, marker='v', color='red', label='Sell Signal', zorder=5)
    axs[0].set_title(f'{symbol} Price with Buy/Sell Signals')
    axs[0].legend()
    axs[0].grid(True)

    axs[1].plot(results_df['equity'], label='Equity Curve', color='blue')
    axs[1].set_title('Equity Curve')
    axs[1].legend()
    axs[1].grid(True)

    axs[2].plot(results_df['position'], label='Position Size', color='orange')
    axs[2].set_title('Position Size with Strategy Annotations')
    for i in range(0, len(results_df), max(1, len(results_df) // 10)):
        axs[2].annotate(results_df['strategy'].iloc[i], (i, results_df['position'].iloc[i]),
                        textcoords="offset points", xytext=(0, 10), ha='center', fontsize=8, rotation=45)
    axs[2].legend()
    axs[2].grid(True)

    plt.tight_layout()
    plt.show()

    return {
        'fixed': np.array(returns_fixed),
        'kelly': np.array(returns_kelly),
    }
def evaluate_backtest(returns_dict):
    for k, r in returns_dict.items():
        cum_return = np.sum(r)
        sharpe = np.mean(r) / np.std(r) * np.sqrt(252) if np.std(r) > 0 else 0
        print(f"{k.capitalize()} Sizing | Total Return: {cum_return*100:.2f}% | Sharpe: {sharpe:.2f}")


def assign_state_labels(model):
    """
    Assigns dynamic labels to HMM states based on mean price change per state.

    Args:
        model: Fitted hmmlearn GaussianHMM model.

    Returns:
        dict mapping from state index to label.
    """
    means = model.means_.mean(axis=1)
    sorted_idx = np.argsort(means)
    n_states = len(means)

    state_mapping = {}

    if n_states == 2:
        # Simple: low/high
        labels = ['low', 'high']
    elif n_states == 3:
        # Classic low/medium/high
        labels = ['low', 'medium', 'high']
    else:
        # More than 3 states → use numeric levels or quantile-style labels
        # Example: level_0, level_1, ..., level_N
        labels = [f'level_{i}' for i in range(n_states)]
        # Alternatively:
        # labels = [f'quantile_{i+1}' for i in range(n_states)]

    for i, state in enumerate(sorted_idx):
        state_mapping[state] = labels[i]

    print(f"Means per state: {means}")
    print(f"State mapping: {state_mapping}")

    return state_mapping

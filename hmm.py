import numpy as np
import pandas as pd
import yfinance as yf
from hmmlearn.hmm import GaussianHMM
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.metrics import log_loss
from data_aggregation import *

def welch_baum(symbol, granularity):
    #Step 1: Load data
    #data = load_data(granularity, symbol)
    ticker = "^GSPC"
    data = yf.download(ticker, start="2020-01-01", end="2025-05-15")
    data = data.rename(columns={'Close':'close'})

    # Step 2: Compute log returns
    data['log_return'] = np.log(data['close'] / data['close'].shift(1))
    data = data.dropna()

    # Step 3: Fit HMM to log returns
    returns = data['log_return'].values.reshape(-1, 1)
    model = GaussianHMM(n_components=3, covariance_type="full", n_iter=10000)
    model.fit(returns)
    hidden_states = model.predict(returns)
    data['state'] = hidden_states

    # Step 4: Identify bull/bear regime based on average return per state
    state_means = [returns[hidden_states == i].mean() for i in range(model.n_components)]
    bull_state = np.argmax(state_means)
    bear_state = np.argmin(state_means)

    # Step 5: Create strategy return:
    # Long in bull state, short in bear state
    data['position'] = np.where(data['state'] == bull_state, 1, -1)
    data['strategy_return'] = data['position'] * data['log_return']

    # Step 6: Calculate cumulative returns
    data['market_cum'] = np.exp(data['log_return'].cumsum())
    data['strategy_cum'] = np.exp(data['strategy_return'].cumsum())

    total_return = data['strategy_cum'].iloc[-1]
    print('Total return for Welch-Baum algorithm: ', total_return)

    # Step 7: Plot results
    plt.figure(figsize=(14, 6))
    plt.plot(data.index, data['market_cum'], label="Buy & Hold", linewidth=2)
    plt.plot(data.index, data['strategy_cum'], label="HMM Long/Short Strategy", linewidth=2)
    plt.title("Strategy: HMM Regime Switching")
    plt.xlabel("Date")
    plt.ylabel("Cumulative Return (Starting at $1)")
    plt.legend()
    plt.grid(True)
    plt.show()


def train_hmm_with_restarts_and_cv_old(data, n_components=2, n_splits=5, n_restarts=10, random_state=None):
    best_model = None
    best_score = -np.inf  # Log-likelihood is maximized
    rng = np.random.default_rng(random_state)
    data = data.rename(columns={'Close': 'close'})
    data['log_return'] = np.log(data['close'] / data['close'].shift(1))
    data = data.dropna()
    X = data['log_return'].values.reshape(-1, 1)

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    for restart in range(n_restarts):
        scores = []
        for train_index, val_index in kf.split(X):
            X_train, X_val = X[train_index], X[val_index]
            model = GaussianHMM(n_components=n_components, covariance_type='full', n_iter=100, tol=1e-4)

            # Random initialization (set startprob_ and transmat_ if desired)
            model.startprob_ = rng.dirichlet(np.ones(n_components))
            model.transmat_ = rng.dirichlet(np.ones(n_components), size=n_components)

            try:
                model.fit(X_train)
                score = model.score(X_val)  # Log-likelihood on validation
                scores.append(score)
            except:
                scores.append(-np.inf)

        avg_score = np.mean(scores)
        print(f"Restart {restart + 1}/{n_restarts}, CV log-likelihood: {avg_score:.2f}")

        if avg_score > best_score:
            best_score = avg_score
            best_model = model

    print(f"\n✅ Best model score (CV log-likelihood): {best_score:.2f}")
    return best_model


from hmmlearn.hmm import GaussianHMM
from sklearn.model_selection import KFold


def train_and_evaluate_hmm(X, n_components, n_splits=5, n_restarts=5, n_iter=100, random_state=None):
    rng = np.random.default_rng(random_state)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    best_model = None
    best_loglik = -np.inf

    logliks = []
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X), 1):
        X_train, X_val = X[train_idx], X[val_idx]
        scored_models = []  # list of tuples (score, model)

        for restart_i in range(n_restarts):
            model = GaussianHMM(n_components=n_components, covariance_type='full', n_iter=n_iter, tol=1e-4,
                                random_state=rng.integers(0, 1e9))
            model.startprob_ = rng.dirichlet(np.ones(n_components))
            model.transmat_ = rng.dirichlet(np.ones(n_components), size=n_components)

            try:
                model.fit(X_train)
                score = model.score(X_val)
                scored_models.append((score, model))
                print(f"Fold {fold_idx}, Restart {restart_i + 1}, LogLik: {score:.2f}")
            except Exception as e:
                print(f"Fold {fold_idx}, Restart {restart_i + 1}, Failed: {e}")

        if not scored_models:
            print(f"Fold {fold_idx}: All restarts failed, skipping this fold.")
            continue

        # Find best scoring model in this fold
        max_score, best_fold_model = max(scored_models, key=lambda x: x[0])
        logliks.append(max_score)
        if max_score > best_loglik:
            best_loglik = max_score
            best_model = best_fold_model

    if not logliks:
        raise ValueError("All folds failed to fit any model successfully.")
    avg_loglik = np.mean(logliks)
    return best_model, avg_loglik


def calculate_num_params(n_components, n_features):
    """
    Estimate number of free parameters in GaussianHMM with full covariance.
    """
    # Transition probabilities (rows sum to 1): n*(n-1)
    # Initial state distribution (sums to 1): n-1
    # Means: n * n_features
    # Covariances (full): n * n_features * (n_features + 1) / 2
    n = n_components
    f = n_features
    trans_params = n * (n - 1)
    start_params = n - 1
    means_params = n * f
    cov_params = n * f * (f + 1) / 2
    return trans_params + start_params + means_params + cov_params


def select_best_hmm_model_with_cv(X, n_components_range, criterion='bic', n_splits=5, n_restarts=5, n_iter=100,
                                  random_state=None):
    """
    Tune number of states by cross-validation with random restarts, selecting by AIC or BIC.
    """
    best_score = np.inf
    best_model = None
    best_n_components = None
    scores = {}

    n_features = X.shape[1]

    for n in n_components_range:
        print(f"Training models with {n} states...")
        model, avg_loglik = train_and_evaluate_hmm(X, n, n_splits=n_splits, n_restarts=n_restarts, n_iter=n_iter,
                                                   random_state=random_state)

        n_params = calculate_num_params(n, n_features)

        if criterion.lower() == 'aic':
            score = -2 * avg_loglik + 2 * n_params
        elif criterion.lower() == 'bic':
            score = -2 * avg_loglik + n_params * np.log(X.shape[0])
        else:
            raise ValueError("criterion must be 'aic' or 'bic'")

        scores[n] = score
        print(f"States: {n}, Avg. CV LogLik: {avg_loglik:.2f}, {criterion.upper()}: {score:.2f}")

        if score < best_score:
            best_score = score
            best_model = model
            best_n_components = n

    print(f"\n✅ Best number of states by {criterion.upper()}: {best_n_components}")
    return best_model, best_n_components, scores


def backtest_hmm(model, X, prices):
    """
    Backtests an HMM trading strategy and returns cumulative returns.

    Parameters:
        model: trained hmmlearn model
        X: feature array of shape (n_samples, n_features)
        prices: pd.Series of aligned prices (length = n_samples)

    Returns:
        pd.Series of cumulative returns
    """
    # Predict hidden states
    hidden_states = model.predict(X)  # length N

    # Example strategy: long on state 0, short on state 1
    signals = np.zeros(len(hidden_states))
    signals[hidden_states == 0] = 1
    signals[hidden_states == 1] = -1

    # Ensure arrays are 1D
    signals = np.asarray(signals).flatten()
    price_returns = prices.pct_change().fillna(0).values.flatten()

    # Strategy return: yesterday's signal * today's return
    strategy_returns = np.insert(signals[:-1] * price_returns[1:], 0, 0)

    # Cumulative return
    cumulative_returns = np.cumprod(1 + strategy_returns) - 1

    return pd.Series(cumulative_returns, index=prices.index)

#def buy_and_hold(prices):
#    """
#    Calculates cumulative returns for a buy-and-hold strategy.
#
#    Parameters:
#        prices: pd.Series of price data
#
#    Returns:
#        pd.Series of cumulative returns (buy and hold)
#    """
#    returns = prices.pct_change().fillna(0)
#    cumulative_returns = np.cumprod(1 + returns) - 1
#    return cumulative_returns


# Advanced HMM Trading Strategies Based on Hidden States with Backtesting

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def strategy_naive(model, X):
    hidden_states = model.predict(X)
    signals = np.where(hidden_states == np.argmax(np.bincount(hidden_states)), 1, -1)
    return signals.astype(float)

def strategy_expected_return(model, X, returns):
    hidden_states = model.predict(X)
    state_returns = {i: np.mean(returns[hidden_states == i]) for i in range(model.n_components)}
    signals = np.array([np.sign(state_returns[s]) for s in hidden_states], dtype=float)
    return signals

def strategy_probabilistic(model, X, returns):
    hidden_states = model.predict(X)
    state_returns = {i: np.mean(returns[hidden_states == i]) for i in range(model.n_components)}
    state_probs = model.predict_proba(X)
    expected_returns = np.dot(state_probs, [state_returns[i] for i in range(model.n_components)])
    signals = np.sign(expected_returns).astype(float)
    return signals

def strategy_risk_adjusted(model, X, returns):
    hidden_states = model.predict(X)
    state_returns = {i: np.mean(returns[hidden_states == i]) for i in range(model.n_components)}
    state_vols = {i: np.std(returns[hidden_states == i]) for i in range(model.n_components)}
    weights = {i: state_returns[i] / state_vols[i] if state_vols[i] != 0 else 0 for i in state_returns}
    signals = np.array([weights[s] for s in hidden_states], dtype=float)
    signals = np.sign(signals)
    return signals

def strategy_transition_only(model, X):
    hidden_states = model.predict(X)
    transitions = hidden_states[1:] != hidden_states[:-1]
    entry_points = np.insert(transitions, 0, False)
    signals = np.zeros_like(hidden_states, dtype=float)
    diffs = np.diff(np.insert(hidden_states, 0, hidden_states[0]))
    diffs = diffs[entry_points]
    signals[entry_points] = np.sign(diffs)
    return signals

def strategy_with_technical_filter_old(model, X, prices):
    hidden_states = model.predict(X)
    ma_short = prices.rolling(window=5).mean()
    ma_long = prices.rolling(window=20).mean()
    crossover = (ma_short > ma_long).astype(int) - (ma_short < ma_long).astype(int)
    crossover = crossover.fillna(0).values
    signals = np.where(hidden_states == 0, crossover, 0).astype(float)
    return signals

def strategy_with_technical_filter(model, X, prices):
    hidden_states = model.predict(X)
    dominant_state = np.argmax(np.bincount(hidden_states))  # Most frequent state

    # Compute moving averages
    ma_short = prices.rolling(window=5).mean()
    ma_long = prices.rolling(window=20).mean()

    # Compute crossover signal
    crossover = (ma_short > ma_long).astype(int) - (ma_short < ma_long).astype(int)
    crossover = crossover.fillna(0)

    # Align and flatten
    crossover = crossover[-len(X):].to_numpy().flatten()

    # Apply regime filter
    signals = np.where(hidden_states == dominant_state, crossover, 0).astype(float)
    return signals


def strategy_regime_models(model, X, returns):
    hidden_states = model.predict(X)
    signals = np.zeros_like(hidden_states, dtype=float)
    for state in np.unique(hidden_states):
        idx = hidden_states == state
        state_ret = returns[idx]
        mean_ret = np.mean(state_ret)
        signals[idx] = np.sign(mean_ret)
    return signals

def prepare_features(prices):
    log_returns = np.diff(np.log(prices))
    vol = pd.Series(log_returns).rolling(window=10).std().fillna(0).values
    return np.column_stack([log_returns[9:], vol[9:]]), log_returns[9:]

def backtest_strategy(signals, returns, index):
    signals = np.asarray(signals).flatten()
    returns = np.asarray(returns).flatten()
    min_len = min(len(signals), len(returns))
    signals = signals[:min_len]
    returns = returns[:min_len]
    strategy_returns = signals * returns
    cumulative_returns = np.cumprod(1 + strategy_returns) - 1
    return pd.Series(cumulative_returns, index=index[:len(cumulative_returns)])

def buy_and_hold(prices):
    returns = prices.pct_change().fillna(0)
    return returns

def get_signals(strategy_name, model, X, returns, aligned_prices):

    strategy_map = {
        "Naive": strategy_naive,
        "Expected Return": strategy_expected_return,
        "Probabilistic": strategy_probabilistic,
        "Risk Adjusted": strategy_risk_adjusted,
        "Transition Only": strategy_transition_only,
        "Technical Filter": strategy_with_technical_filter,
        "Regime Models": strategy_regime_models
    }
    strategy_func = strategy_map[strategy_name]
    # Pass required arguments depending on strategy signature:
    if strategy_name in  ["Naive", "Transition Only"]:
        return strategy_func(model, X)
    elif strategy_name in ["Expected Return", "Probabilistic", "Risk Adjusted", "Regime Models"]:
        return strategy_func(model, X, returns)
    else:
        # Handle other strategies accordingly
        return strategy_func(model, X, returns, aligned_prices[-len(X):])


def compute_metrics(strategy_returns):
    final_return = strategy_returns.iloc[-1]
    n_days = len(strategy_returns)
    annualized_return = (1 + final_return) ** (252 / n_days) - 1

    daily_returns = strategy_returns.diff().fillna(0)
    volatility = daily_returns.std() * np.sqrt(252)

    sharpe_ratio = annualized_return / volatility if volatility != 0 else np.nan

    return {
        "Final Return": final_return,
        "Annualized Return": annualized_return,
        "Volatility": volatility,
        "Sharpe Ratio": sharpe_ratio
    }


def plot_strategies(strategy_results):
    fig, ax = plt.subplots(figsize=(14, 8))
    for name, result in strategy_results.items():
        ax.plot(result.index, result.values, label=name)
    ax.set_title('Strategy Comparison')
    ax.set_xlabel('Date')
    ax.set_ylabel('Cumulative Return')
    ax.legend(loc='best')
    ax.grid(True)
    fig.tight_layout()
    plt.show()

def run_all_strategies(model, X, returns, aligned_prices, ticker, ticker_IB):
    print("Running all strategies for ", ticker_IB)
    index = aligned_prices.index[-len(returns):]
    strategies = {
        "Naive": strategy_naive(model, X),
        "Expected Return": strategy_expected_return(model, X, returns),
        "Probabilistic": strategy_probabilistic(model, X, returns),
        "Risk Adjusted": strategy_risk_adjusted(model, X, returns),
        "Transition Only": strategy_transition_only(model, X),
        "Technical Filter": strategy_with_technical_filter(model, X, aligned_prices[-len(X):]),
        "Regime Models": strategy_regime_models(model, X, returns)
    }
    results = {name: backtest_strategy(sig[:len(returns)], returns, index) for name, sig in strategies.items()}
    bh_returns = buy_and_hold(aligned_prices)
    results["Buy and Hold"] = backtest_strategy(np.ones_like(bh_returns), bh_returns, aligned_prices.index)

    print("Performance Metrics:\n")
    for name, series in results.items():
        metrics = compute_metrics(series)
        print(f"{name}:")
        for key, value in metrics.items():
            print(f"  {key}: {value:.4f}")
        print()

    best_strategy = max(results.items(), key=lambda x: compute_metrics(x[1])['Annualized Return'])[0]

    print(f"Best strategy for {ticker} is: {best_strategy}")

    # Save best strategy to a file for live use
    with open(os.path.join('strategies','best_strategy_'+ticker_IB+'.txt'), 'w') as f:
        f.write(best_strategy)

    return results

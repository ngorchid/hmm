from ib_insync import IB, MarketOrder, Forex, Stock, util
import pickle
from hmm import *
import json
import os
from collections import deque
import numpy as np
import pandas as pd
from position_store import load_positions, save_positions
import logging
from datetime import datetime, time
from functions import (compute_price_features, compute_vol_features, compute_zscore,
                       compute_volatility_scaler, send_email_notification)
from dotenv import load_dotenv

load_dotenv()

MAX_BUFFER_SIZE = 100  # adjust as needed

position = None  # can be 'LONG', 'SHORT', or None

# Pairs that share USD directional exposure. EURUSD long = short USD,
# USDCHF long = long USD, so opposite price-signs = same USD direction.
USD_CORRELATED_PAIRS = {
    'EURUSD': 'USDCHF',
    'USDCHF': 'EURUSD',
}
CORRELATION_DISCOUNT = 0.5

strategy_map = {
        "Naive": strategy_naive,
        "Expected Return": strategy_expected_return,
        "Probabilistic": strategy_probabilistic,
        "Risk Adjusted": strategy_risk_adjusted,
        "Transition Only": strategy_transition_only,
        "Technical Filter": strategy_with_technical_filter,
        "Regime Models": strategy_regime_models
    }

def create_contract(symbol: str, sec_type: str, currency: str = 'USD', exchange: str = None):
    if sec_type == 'CASH':  # Forex
        return Forex(symbol)
    elif sec_type == 'STK':  # Stock
        return Stock(symbol, exchange=exchange or 'SMART', currency=currency)
    else:
        raise ValueError(f"Unsupported security type: {sec_type}")

def load_strategy(inst):
    path = os.path.join("strategies", f"best_strategy_{inst.symbol}.txt")
    with open(path, "r") as f:
        name = f.read().strip()
        return strategy_map[name]

def load_model(inst, dim):
    path = os.path.join("models", f"hmm_model_{dim}{inst.symbol}.pkl")
    with open(path, "rb") as f:
        model = pickle.load(f)
        return model


class InstrumentState:
    def __init__(
        self,
        ib,
        symbol,
        model_price,
        model_vol,
        sec_type,
        order_size=10000,
        stop_loss_pct=0.1,
        take_profit_pct=0.2,
        price_lookback=5,
        currency='USD',
        exchange=None,
        feature_window = 0,
        interval_sec = 3600,
        bar_size = '1 day',
        duration = '30 D',
        strategy=None,
        strategy_window = None
    ):
        self.ib = ib
        self.symbol = symbol
        self.model_price = load_model(self,'price')
        self.model_vol = load_model(self, 'vol')
        self.strategy_fn = load_strategy(self)
        self.order_size = order_size
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.price_lookback = price_lookback
        self.sec_type = sec_type
        self.contract = create_contract(symbol, sec_type, currency, exchange)
        self.feature_window = feature_window
        self.interval_sec = interval_sec
        self.bar_size = bar_size
        self.duration = duration
        self.last_bar_time = None
        self.last_signal_date = None
        self.data_buffer = deque(maxlen=MAX_BUFFER_SIZE)
        self.positions = load_positions()
        self.position = self.positions.get(self.symbol, 0)
        self.entry_price = None
        self.market_data = None
        self.notifier = None
        self.strategy = None
        self.strategy_window = strategy_window if strategy_window is not None else deque(maxlen=10)
    #def fetch_price(self):
    #    if not self.market_data:
    #        # Important: Syntax is self.ib.reqMktData(contract, genericTickList, snapshot, regulatorySnapshot)
    #        # snapshot = True means no live data but delayed. Change to False if special API market data subsriptions are in place
    #        self.market_data = self.ib.reqMktData(self.contract, '', True, False)
    #    price = self.market_data.midpoint() if self.sec_type == 'CASH' else self.market_data.last
    #    return price

    def fetch_price(self):
        whatToShow = 'MIDPOINT' if self.sec_type == 'CASH' else 'TRADES'

        bars = self.ib.reqHistoricalData(
            self.contract,
            endDateTime='',
            durationStr='1 D',
            barSizeSetting='1 min',
            whatToShow=whatToShow,
            useRTH=False,
            formatDate=1,
            keepUpToDate=False
        )
        if not bars:
            return None
        return bars[-1].close

    def fetch_recent_bars(self):
        bars = self.ib.reqHistoricalData(
            self.contract,
            endDateTime='',
            durationStr=self.duration,
            barSizeSetting=self.bar_size,
            whatToShow='MIDPOINT',
            useRTH=False,
            formatDate=1
        )

        if not bars:
            return None

        df = util.df(bars)
        df.set_index('date', inplace=True)
        return df

    def place_order(self, action):
        if action == 'BUY':
            self.ib.placeOrder(self.contract, MarketOrder('BUY', self.order_size))
            self.position = 1
        elif action == 'SELL':
            self.ib.placeOrder(self.contract, MarketOrder('SELL', self.order_size))
            self.position = -1
        #self.entry_price = self.fetch_price()

    def close_position(self):
        if self.position == 1:
            self.ib.placeOrder(self.contract, MarketOrder('SELL', self.order_size))
        elif self.position == -1:
            self.ib.placeOrder(self.contract, MarketOrder('BUY', self.order_size))
        self.position = 0

    def should_exit(self, current_price):
        if self.entry_price is None or self.position == 0:
            return False
        change = (current_price - self.entry_price) / self.entry_price
        sl = self.stop_loss_pct / 100.0
        tp = self.take_profit_pct / 100.0
        pos_sign = np.sign(self.position)
        if pos_sign > 0 and (change >= tp or change <= -sl):
            return True
        if pos_sign < 0 and (-change >= tp or -change <= -sl):
            return True
        return False

    def execute_trade(self, signal, price):
        desired_position = int(np.sign(signal))

        if self.should_exit(price):
            msg = f"[{self.symbol}] Exit triggered at {price:.4f}"
            self.close_position()
            self.ib.sleep(1)
            logging.info(msg)
            if self.notifier:
                self.notifier.send("Trade Executed", msg)

        elif self.position == 0:
            if desired_position == 1:
                msg = f"[{self.symbol}] Opening LONG at {price:.4f}"
                self.place_order('BUY')
                self.ib.sleep(1)
                logging.info(msg)
                if self.notifier:
                    self.notifier.send("Trade Executed", msg)
            elif desired_position == -1:
                msg = f"[{self.symbol}] Opening SHORT at {price:.4f}"
                self.place_order('SELL')
                self.ib.sleep(1)
                logging.info(msg)
                if self.notifier:
                    self.notifier.send("Trade Executed", msg)


        elif self.position == 1 and desired_position == -1:
            msg = f"[{self.symbol}] Switching LONG to SHORT at {price:.4f}"
            self.close_position()
            self.ib.sleep(1)
            self.place_order('SELL')
            self.ib.sleep(1)
            logging.info(msg)
            if self.notifier:
                self.notifier.send("Trade Executed", msg)

        elif self.position == -1 and desired_position == 1:
            msg = f"[{self.symbol}] Switching SHORT to LONG at {price:.4f}"
            self.close_position()
            self.ib.sleep(1)
            self.place_order('BUY')
            self.ib.sleep(1)
            logging.info(msg)
            if self.notifier:
                self.notifier.send("Trade Executed", msg)

        self.position = desired_position
        self.positions[self.symbol] = self.position
        save_positions(self.positions)


# === Feature Extraction ===
def extract_features(prices):
    prices = np.array(prices)
    log_returns = np.diff(np.log(prices))
    return log_returns.reshape(-1, 1)


def disconnect_ib(ib: IB):
    ib.disconnect()


class LiveHMMTrader:
    def __init__(self, instruments, position_file='positions.json', base_size=1.0, kelly_fraction=0.25,
                 daily_loss_limit=0.02, max_drawdown_limit=0.05, risk_per_trade=0.01):
        self.instruments = instruments
        self.base_size = base_size
        self.kelly_fraction = kelly_fraction
        self.position_file = position_file
        self.positions = self.load_positions()
        self.daily_loss_limit = daily_loss_limit    # halt if down >2% on the day
        self.max_drawdown_limit = max_drawdown_limit  # halt permanently if down >5% from peak
        self.risk_per_trade = risk_per_trade          # target 1% of equity at risk per trade
        self.trading_halted = False
        self.min_kelly_trades = 50    # use fixed fraction until this many trades are observed
        self.kelly_ewm_decay = 0.94   # RiskMetrics decay; half-life ≈ 11 trades
        self.kelly_window = 100       # cap: ignore returns older than this many trades
        self.kelly_floor = 0.5        # minimum Kelly multiplier — prevents full shutdown on negative expected returns
        self.confirmation_bars = 2    # consecutive identical signals required before acting

    def load_positions(self):
        """
        Load positions from JSON file or initialize empty positions.
        """
        if os.path.exists(self.position_file):
            with open(self.position_file, 'r') as f:
                return json.load(f)
        else:
            return {inst: 0.0 for inst in self.instruments}

    def save_positions(self):
        with open(self.position_file, 'w') as f:
            json.dump(self.positions, f)

    def check_risk_limits(self, ib):
        """
        Fetch current account equity from IB and enforce daily loss and
        max drawdown limits. Returns account equity (float) if trading is
        allowed, or None if this cycle should be skipped.
        """
        if self.trading_halted:
            logging.warning("Trading halted due to max drawdown breach. Skipping.")
            return None

        try:
            summary = ib.accountSummary()
            net_liq_item = next(
                (item for item in summary if item.tag == 'NetLiquidation' and item.currency == 'USD'), None
            )
            if net_liq_item is None:
                logging.warning("Could not fetch NetLiquidation from IB — skipping risk check")
                return None
            account_equity = float(net_liq_item.value)
        except Exception as e:
            logging.error(f"Failed to fetch account equity: {e}")
            return None

        # Daily loss check
        try:
            with open("previous.log") as f:
                prev_equity = float(f.read().strip())
            daily_pnl_pct = (account_equity - prev_equity) / prev_equity
            if daily_pnl_pct < -self.daily_loss_limit:
                msg = (f"Daily loss limit hit: {daily_pnl_pct*100:.2f}% "
                       f"(limit: -{self.daily_loss_limit*100:.1f}%). No trades today.")
                logging.warning(msg)
                send_email_notification(subject="Daily Loss Limit Hit", message=msg,
                                        to_email=os.getenv('TO_EMAIL'))
                return None
        except FileNotFoundError:
            pass  # first run — no baseline yet

        # Max drawdown check (from peak equity)
        peak_file = "peak_equity.log"
        try:
            with open(peak_file) as f:
                peak_equity = float(f.read().strip())
        except FileNotFoundError:
            peak_equity = account_equity

        if account_equity > peak_equity:
            peak_equity = account_equity
            with open(peak_file, "w") as f:
                f.write(str(peak_equity))

        drawdown_pct = (account_equity - peak_equity) / peak_equity
        if drawdown_pct < -self.max_drawdown_limit:
            msg = (f"Max drawdown limit hit: {drawdown_pct*100:.2f}% from peak "
                   f"(limit: -{self.max_drawdown_limit*100:.1f}%). Trading halted.")
            logging.warning(msg)
            self.trading_halted = True
            send_email_notification(subject="Max Drawdown — Trading Halted", message=msg,
                                    to_email=os.getenv('TO_EMAIL'))
            return None

        return account_equity

    def compute_equity_order_size(self, account_equity, current_price, stop_loss_pct):
        """
        Compute base position size (in units) so that hitting the stop-loss
        costs exactly risk_per_trade * account_equity.
          dollar_risk     = account_equity * risk_per_trade
          stop_per_unit   = current_price * stop_loss_pct / 100
          units           = dollar_risk / stop_per_unit
        """
        dollar_risk = account_equity * self.risk_per_trade
        stop_per_unit = current_price * stop_loss_pct / 100.0
        if stop_per_unit <= 0:
            return 0
        return dollar_risk / stop_per_unit

    def compute_kelly_size(self, hist_returns):
        if len(hist_returns) < self.min_kelly_trades:
            return self.base_size * self.kelly_fraction  # not enough history yet

        returns = np.array(hist_returns[-self.kelly_window:])
        n = len(returns)

        # Exponentially weighted mean and variance (recent trades weighted more)
        decay = self.kelly_ewm_decay
        weights = np.array([decay ** (n - 1 - i) for i in range(n)])
        weights /= weights.sum()

        exp_mean = np.dot(weights, returns)
        exp_var = np.dot(weights, (returns - exp_mean) ** 2)
        exp_std = np.sqrt(exp_var)

        if exp_std > 0:
            kelly_factor = exp_mean / (exp_std ** 2)
            return self.base_size * self.kelly_fraction * max(min(kelly_factor, 2.0), self.kelly_floor)
        else:
            return self.base_size * self.kelly_fraction

    def determine_position(self, signal, certainty, hist_returns):
        if signal is None or signal == 'exit':
            return 0.0

        vol_scaler = compute_volatility_scaler(hist_returns)
        kelly_size = self.compute_kelly_size(hist_returns)
        size = kelly_size * certainty * vol_scaler

        return size if signal == 'long' else -size

    def _apply_correlation_discount(self, symbol, desired_pos):
        """
        Scale down position when this instrument and its correlated peer
        are both expressing the same USD directional bet.
        EURUSD long = short USD; USDCHF long = long USD.
        Opposite price-signs → same USD direction → apply discount.
        """
        peer = USD_CORRELATED_PAIRS.get(symbol)
        if peer is None:
            return desired_pos
        peer_pos = self.positions.get(peer, 0.0)
        if peer_pos == 0.0 or desired_pos == 0.0:
            return desired_pos
        same_usd_direction = (desired_pos * peer_pos) < 0
        if same_usd_direction:
            return desired_pos * CORRELATION_DISCOUNT
        return desired_pos

    def handle_instrument(self, instrument, account_equity=None):
        try:
            now = datetime.now()
            if instrument.last_bar_time is None or (
                    now - instrument.last_bar_time).total_seconds() >= instrument.interval_sec:
                bars = instrument.fetch_recent_bars()
                instrument.last_bar_time = now

                if bars is None or len(bars) < 2:
                    msg = f"{instrument.symbol}: insufficient data"
                    logging.warning(msg)
                    send_email_notification(
                        subject="Error",
                        message=msg,
                        to_email=os.getenv('TO_EMAIL')
                    )
                    return

                price = bars['close'].values
                current_price = price[-1]

                # Sync position so should_exit uses the latest known value
                instrument.position = self.positions.get(instrument.symbol, 0.0)

                # Stop-loss / take-profit checked on every tick
                if instrument.should_exit(current_price):
                    msg = f"[{instrument.symbol}] SL/TP exit at {current_price:.5f} (entry {instrument.entry_price:.5f})"
                    logging.info(msg)
                    instrument.close_position()
                    instrument.entry_price = None
                    self.positions[instrument.symbol] = 0.0
                    self.save_positions()
                    send_email_notification(subject="Exit Triggered", message=msg, to_email=os.getenv('TO_EMAIL'))
                    return

                price_hmm = instrument.model_price
                vol_hmm = instrument.model_vol
                price_features = compute_price_features(bars)
                vol_features = compute_vol_features(bars)

                if len(price_features) == 0 or len(vol_features) == 0:
                    msg = f"{instrument.symbol}: feature computation returned empty array (insufficient history)"
                    logging.warning(msg)
                    send_email_notification(subject="Error", message=msg, to_email=os.getenv('TO_EMAIL'))
                    return

                spread_zscore = compute_zscore(bars['close'])
                return_history = (price[1:] / price[:-1]) - 1
                self.trade_step(instrument=instrument,
                                price_hmm=price_hmm,
                                vol_hmm=vol_hmm,
                                price_feat=price_features,
                                vol_feat=vol_features,
                                zscore=spread_zscore,
                                hist_returns=return_history,
                                current_price=current_price,
                                account_equity=account_equity)
        except Exception as e:
            err_msg = f"Error processing {instrument.symbol}: {e}"
            logging.error(err_msg)
            send_email_notification(
                subject="Error",
                message=err_msg,
                to_email=os.getenv('TO_EMAIL')
            )

    def trade_step(self, instrument, price_hmm, vol_hmm, price_feat, vol_feat, zscore, hist_returns, current_price, account_equity=None):
        """
        Execute one trading decision step for an instrument.
        """
        # Predict states + certainty — use [-1] to get the most recent bar's state
        price_state = price_hmm.model.predict(price_feat)[-1]
        vol_state = vol_hmm.model.predict(vol_feat)[-1]
        price_certainty = price_hmm.model.predict_proba(price_feat)[-1][price_state]
        vol_certainty = vol_hmm.model.predict_proba(vol_feat)[-1][vol_state]
        combined_certainty = price_certainty * vol_certainty

        # Label states
        price_label = price_hmm.state_mapping[price_state]
        vol_label = vol_hmm.state_mapping[vol_state]
        strategy = None

        if instrument.symbol in ['SPY', 'USDJPY', 'EXSA.DE']:
            if price_label in ['low', 'level_0', 'level_1', 'level_2'] and vol_label in ['low', 'level_0', 'level_1', 'medium']:
                strategy = 'mean_reversion'
            elif price_label in ['high', 'medium',  'level_3',
                                 'level_4']:  # and vol_label not in ['low', 'level_0', 'level_1']:
                strategy = 'trend_following'
            else:
                strategy = None
        # following works for GPBUSD
        elif instrument.symbol in ['GBPUSD']:
            if price_label in ['low', 'level_0'] and vol_label in ['low', 'level_0', 'level_1', 'medium']:
                strategy = 'mean_reversion'
            elif price_label in ['high', 'medium', 'level_1', 'level_2', 'level_3',
                                 'level_4']:  # and vol_label not in ['low', 'level_0', 'level_1']:
                strategy = 'trend_following'
            else:
                strategy = None
        elif instrument.symbol in ['EURUSD','USDCHF']:
            if price_label in ['low', 'level_0', 'level_1'] and vol_label in ['low', 'level_0', 'level_1', 'medium', 'level_2']:
                strategy = 'mean_reversion'
            elif price_label in ['high', 'medium', 'level_2', 'level_3', 'level_4']:
                strategy = 'trend_following'
            else:
                strategy = None

        instrument.strategy = strategy
        # Generate signal
        signal = None
        current_pos = self.positions.get(instrument.symbol, 0.0)
        if strategy == 'mean_reversion':
            if zscore.iloc[-1] < -1.5:
                signal = 'long'
            elif zscore.iloc[-1] > 1.5 and instrument.symbol != 'SPY':
                signal = 'short'
            # Exit at z=0: don't wait for opposite threshold to fire
            elif current_pos > 0 and zscore.iloc[-1] >= 0:
                signal = 'exit'
            elif current_pos < 0 and zscore.iloc[-1] <= 0:
                signal = 'exit'
        elif strategy == 'trend_following':
            if zscore.iloc[-1] > 1.5:
                signal = 'long'
            elif zscore.iloc[-1] < -1.5:
                signal = 'short'

        now = datetime.now()
        allowed_days = range(0, 5)  # Monday=0, Friday=4
        close_start = time(22, 0)
        close_end = time(22, 5)
        act_on_strategy = False
        in_close_window = now.weekday() in allowed_days and close_start <= now.time() <= close_end
        already_acted_today = instrument.last_signal_date == now.date()
        if in_close_window and not already_acted_today:
            instrument.strategy_window.append(strategy + str(signal))
            instrument.last_signal_date = now.date()
            # Require confirmation_bars consecutive identical non-null signals
            recent = list(instrument.strategy_window)[-self.confirmation_bars:]
            if (len(recent) == self.confirmation_bars
                    and len(set(recent)) == 1
                    and 'None' not in recent[-1]):
                act_on_strategy = True

        # Determine desired position, then discount if correlated peer is same USD direction
        desired_pos = self.determine_position(signal, combined_certainty, hist_returns)
        desired_pos = self._apply_correlation_discount(instrument.symbol, desired_pos)

        # Calculate delta to order
        delta = desired_pos - current_pos
        if act_on_strategy:
            msg = str(instrument.symbol) + ": strategy: "+str(strategy) + ", signal: "+str(signal)
            msg = msg + "\n" + "current_pos: "+str(current_pos) +", desired_pos: "+str(desired_pos)

        if signal is None:
            desired_pos = 0.0
            delta = -current_pos

        # Exit signals bypass confirmation window — close immediately
        if signal == 'exit' and current_pos != 0.0:
            self.submit_order(instrument, -current_pos, current_price, account_equity)
            self.positions[instrument.symbol] = 0.0
            self.save_positions()
        elif abs(delta) > 1e-1 and act_on_strategy:  # avoid tiny/noise trades
            self.submit_order(instrument, delta, current_price, account_equity)
            self.positions[instrument.symbol] = desired_pos
            self.save_positions()





    def submit_order(self, instrument, size_delta, current_price, account_equity=None):
        """
        Submit order — integrate with your IB API or execution logic.
        """
        if account_equity is not None:
            base_units = self.compute_equity_order_size(
                account_equity, current_price, instrument.stop_loss_pct
            )
        else:
            base_units = instrument.order_size  # fallback to fixed size

        print(f"Placing order: {instrument.symbol}, size change: {size_delta:.4f}")
        if size_delta > 0:
            size = int(size_delta * base_units)
            instrument.ib.placeOrder(instrument.contract, MarketOrder('BUY', size))
            msg = f"[{instrument.symbol}] Buying {size} at ~{current_price:.5f}"
        else:
            size = -int(size_delta * base_units)
            instrument.ib.placeOrder(instrument.contract, MarketOrder('SELL', size))
            msg = f"[{instrument.symbol}] Selling {size} at ~{current_price:.5f}"

        instrument.entry_price = current_price
        instrument.position = size_delta
        logging.info(msg)
        with open("trades.log", "a") as f:
            f.write(str(datetime.now()) + " " + msg + "\n")
        send_email_notification(
            subject="Trade Executed",
            message=msg + "\n" + str(instrument.strategy_window),
            to_email=os.getenv('TO_EMAIL')
        )





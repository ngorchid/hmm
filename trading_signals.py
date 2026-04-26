import argparse
from reversion_mean import *
#from data_aggregation import *
from live_trading import *
from ib_insync import IB
from notifier import Notifier
import traceback
import logging
from regime_ensemble import *
import time
import platform
from collections import defaultdict
from dotenv import load_dotenv
import os
from functions import *
import yfinance as yf

import warnings
warnings.filterwarnings("ignore")

load_dotenv()





def main():
    # Create the parser
    parser = argparse.ArgumentParser(description='Run specific routines based on arguments.')

    # Define the arguments
    parser.add_argument('routine',
                        choices=['get_stock_data',  'update_data', 'reversion_to_mean', 'pairwise_reversion_to_mean',
                                 'welch-baum', 'ib_execution', 'train_hmm', 'backtest_hmm', 'live_trading_paper',
                                 'backtest_regime_hmm', "ml_v1"],
                        help='Specify which routine to run')

    # Parse the arguments
    args = parser.parse_args()

    # single currency
    currency_list = ['USDJPY', 'USDCHF', 'EURUSD', 'GBPUSD', 'EURGBP', "EURCHF", 'EURJPY']
    granularity_list = ['daily', 'hourly']
    # pairwise currency
    currency1 = "EURUSD"
    currency2 = "USDCHF"

    granularity = "daily"

    config = load_config("config.yaml")

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler("process.log"),
            logging.StreamHandler()
        ]
    )



    # Call the appropriate routine based on the argument
    if args.routine == 'get_stock_data':
        get_stock_data()
    elif args.routine == 'update_data':
        update_data()
    elif args.routine == "reversion_to_mean":
        for currency in currency_list:
            for granularity in granularity_list:
                print('Evaluating ',currency,' ',granularity )
                aggregate_data(granularity,currency, HASH_FILE)
                mean_reversion_strategy(granularity, currency)
        #reversion_to_mean("daily", "USDCHF")
    elif args.routine == 'pairwise_reversion_to_mean':
        aggregate_data(granularity, currency1, HASH_FILE)
        aggregate_data(granularity, currency2, HASH_FILE)
        pairwise_mean_reversion_strategy(granularity, currency1, currency2)
    elif args.routine == 'welch-baum':
        #currency = "EURUSD"
        #granularity = 'hourly'
        #aggregate_data(granularity, currency, HASH_FILE)
        #welch_baum(currency,granularity)
        pass
    elif args.routine == 'train_hmm':
        for ticker in config["ticker"]:
            filename_price = os.path.join('models','hmm_model_price' + ticker['name_IB'] + '.pkl')
            filename_vol = os.path.join('models', 'hmm_model_vol' + ticker['name_IB'] + '.pkl')
            #data = yf.download(ticker['name'], start=str(ticker['start_dev']), end=str(ticker['end_dev']))
            data = yf.download(ticker['name'], start=str(ticker['start_dev']), end=str(ticker['end_dev']))
            data = data.rename(columns={'Close': 'close'})
            price_features = compute_price_features(data)
            vol_features = compute_vol_features(data)
            spread_zscore = compute_zscore(data['close'])

            # Align everything (drop initial NaNs)
            min_len = min(len(price_features), len(vol_features), len(spread_zscore))
            price_features = price_features[-min_len:]
            vol_features = vol_features[-min_len:]
            spread_zscore = spread_zscore[-min_len:]
            data = data[-min_len:]

            price_hmm = RegimeHMM(min_states=2, max_states=3)
            vol_hmm = RegimeHMM(min_states=2, max_states=3)

            price_hmm.fit(price_features)
            vol_hmm.fit(vol_features)

            # Inspect learned mapping
            print("Price HMM state mapping:", price_hmm.state_mapping)
            print("Vol HMM state mapping:", vol_hmm.state_mapping)
            # Predict entire regime sequences
            #price_states = price_hmm.predict(price_features)
            #vol_states = vol_hmm.predict(vol_features)
            save_model(price_hmm, filename_price)
            save_model(vol_hmm, filename_vol)
    elif args.routine == 'backtest_hmm':
        for ticker in config["ticker"]:
            filename = 'hmm_model_' + ticker['name_IB'] + '.pkl'
            data = yf.download(ticker['name'], start=str(ticker['start_test']), end=str(ticker['end_test']))
            data = data.rename(columns={'Close': 'close'})
            data['log_return'] = np.log(data['close'] / data['close'].shift(1))
            prices = data['close'].iloc[1:]
            data = data.dropna()
            X = data['log_return'].values.reshape(-1, 1)
            returns = prices.pct_change().fillna(0).values.flatten()
            loaded_model = load_model_backtest(os.path.join('models',filename))

            #cumulative_returns = backtest_hmm(loaded_model, X, prices)
            #print(cumulative_returns.tail())
            #buy_and_hold_returns = buy_and_hold(prices)

            #plt.figure(figsize=(12, 6))
            #buy_and_hold_returns.plot(label='Buy and Hold', linestyle='--')
            #cumulative_returns.plot(label='HMM Strategy')
            #plt.title('Strategy Comparison')
            #plt.xlabel('Date')
            #plt.ylabel('Cumulative Return')
            #plt.legend()
            #plt.grid(True)
            #plt.tight_layout()
            #plt.show()
            results = run_all_strategies(loaded_model,X,returns, prices, ticker['name'], ticker['name_IB'])
            plot_strategies(results)

    elif args.routine == 'backtest_regime_hmm':
        for ticker in config['ticker']:
            print(ticker['name_IB'])
            position = 0
            entry_price = 0
            returns = []
            data = yf.download(ticker['name'], start=str(ticker['start_test']), end=str(ticker['end_test']))
            data = data.rename(columns={'Close': 'close'})
            price_features = compute_price_features(data)
            vol_features = compute_vol_features(data)
            spread_zscore = compute_zscore(data['close'])

            # Align everything
            min_len = min(len(price_features), len(vol_features), len(spread_zscore))
            price_features = price_features[-min_len:]
            vol_features = vol_features[-min_len:]
            spread_zscore = spread_zscore[-min_len:]
            data = data[-min_len:]
            filename_price = 'hmm_model_price' + ticker['name_IB'] + '.pkl'
            filename_vol = 'hmm_model_vol' + ticker['name_IB'] + '.pkl'
            price_hmm = load_model_backtest(os.path.join('models', filename_price))
            vol_hmm = load_model_backtest(os.path.join('models', filename_vol))

            # Inputs needed
            close_prices = data['close'].values
            zscores = spread_zscore.values

            results = backtest_with_sizing(ticker['name_IB'],close_prices, zscores, price_hmm, vol_hmm, price_features, vol_features,
                                           base_size=1.0, kelly_fraction=0.25)
            evaluate_backtest(results)




    elif args.routine == 'live_trading_paper':

        notifier = Notifier(api_key=os.getenv('PUSHBULLET_API_KEY'))
        # === Init shared objects ===
        FEATURE_WINDOW = 0
        prev_time = datetime.now()
        #use port 7497 for paper account with TWS
        #PORT = 7497
        #use port 4002 for paper account with IB Gateway
        if platform.system() == 'Windows':
            PORT = 4002
        else:
            PORT = 7497


        ib = IB()
        ib.connect('127.0.0.1', PORT, clientId=1)
        msg = "Connection to IB established"
        logging.info(msg)
        #notifier.send('Info', msg)
        send_email_notification(
            subject="Connection to IB established",
            message="",
            to_email=os.getenv('TO_EMAIL')
        )

        instruments_config = [
            #{
            #    'symbol': 'EURUSD',
            #    'model_price': 'models/hmm_model_priceEURUSD.pkl',
            #    'model_vol': 'models/hmm_model_volEURUSD.pkl',
            #    'order_size': 8000,
            #    'stop_loss_pct': 0.3,
            #    'take_profit_pct': 0.9,
            #    'price_lookback': 5,
            #    'sec_type': 'CASH',
            #    'currency': 'USD',
            #    'feature_window': FEATURE_WINDOW
            #},
            #{
            #    'symbol': 'GBPUSD',
            #    'model': 'models/hmm_model_GBPUSD.pkl',
            #    'order_size': 10000,
            #    'stop_loss_pct': 0.1,
            #    'take_profit_pct': 2.0,
            #    'price_lookback': 5,
            #    'sec_type': 'CASH',
            #    'currency': 'USD',
            #    'feature_window': FEATURE_WINDOW
            #},
            #{
            #    'symbol': 'USDCHF',
            #    'model_price': 'models/hmm_model_priceUSDCHF.pkl',
            #    'model_vol': 'models/hmm_model_volUSDCHF.pkl',
            #    'order_size': 8000,
            #    'stop_loss_pct': 0.3,
            #    'take_profit_pct': 0.9,
            #    'price_lookback': 5,
            #    'sec_type': 'CASH',
            #    'currency': 'USD',
            #    'feature_window': FEATURE_WINDOW
            #},
            #{
            #    'symbol': 'USDJPY',
            #    'model': 'models/hmm_model_USDJPY.pkl',
            #    'order_size': 10000,
            #    'stop_loss_pct': 0.1,
            #    'take_profit_pct': 2.0,
            #    'price_lookback': 5,
            #    'sec_type': 'CASH',
            #    'currency': 'USD',
            #    'feature_window': FEATURE_WINDOW
            #},
            {
                'symbol': 'SPY',
                'model_price': 'models/hmm_model_priceSPY.pkl',
                'model_vol': 'models/hmm_model_volSPY.pkl',
                'order_size': 16,
                'stop_loss_pct': 0.2,
                'take_profit_pct': 2.0,
                'price_lookback': 10,
                'sec_type': 'STK',
                'currency': 'USD',
                'exchange': 'SMART',
                'feature_window': FEATURE_WINDOW
            }
        ]
        trader = LiveHMMTrader(instruments=['SPY'])

        # Initialize all instruments
        instruments = []
        for config in instruments_config:
            inst = InstrumentState(
                ib=ib,
                symbol=config['symbol'],
                model_price=config['model_price'],
                model_vol=config['model_vol'],
                order_size=config['order_size'],
                stop_loss_pct=config['stop_loss_pct'],
                take_profit_pct=config['take_profit_pct'],
                price_lookback=config['price_lookback'],
                sec_type=config['sec_type'],
                currency=config.get('currency', 'USD'),
                exchange=config.get('exchange')
            )
            instruments.append(inst)

        try:
            while True:
                account_equity = trader.check_risk_limits(ib)
                for inst in instruments:
                    inst.notifier = notifier
                    print(inst.symbol)
                    trader.handle_instrument(inst, account_equity=account_equity)
                time.sleep(3600)
                now = datetime.now()
                if not ib.isConnected():
                    print("Disconnected from IB!")
                    # try reconnecting
                    try:
                        ib.connect('127.0.0.1', PORT, clientId=1)
                        msg ="Reconnected to IB"
                        send_email_notification(
                            subject=msg,
                            message="",
                            to_email=os.getenv('TO_EMAIL')
                        )
                    except Exception as e:
                        msg = f"Reconnection failed: {e}"
                        send_email_notification(
                            subject=msg,
                            message="",
                            to_email=os.getenv('TO_EMAIL')
                        )
                if now.hour == 22: #and prev_time.hour<22:
                    prev_time = now
                    summary = ib.accountSummary()
                    net_liq = next(item for item in summary if item.tag == 'NetLiquidation')
                    #currencies = ['USD', 'EUR', 'CHF', 'GBP', 'JPY']
                    #with open("account_inception.json", "r") as f:
                    #    data_inception = json.load(f)
                    msg = f""
                    net_liq_inception = float(os.getenv('NET_LIQ_INCEPTION', '9497.8'))
                    delta = round(float(net_liq.value) - net_liq_inception,2)
                    delta_rel = round(delta * 100.0 / float(net_liq.value),2) #if float(net_liq.value) != 0.0 else 0.0
                    msg = msg + f"NetLiquidation: {net_liq.value}, Change: {delta}, {delta_rel}% \n"
                    with open("previous.log") as f:
                        prev = float(f.read().strip())
                    delta_daily = round(float(net_liq.value) - prev,2)
                    delta_rel_daily = round(delta_daily * 100.0 / float(net_liq.value),2)
                    msg = msg +f"Daily change absolute: {delta_daily}, Daily Change %: {delta_rel_daily}% \n"
                    with open("positions.json") as f:
                        positions = json.load(f)
                    msg = msg + f"Positions:\n"
                    for key, value in positions.items():
                        msg = msg + f"{key}: {value}\n"
                    with open("previous.log","w") as f:
                        value_updated = str(float(net_liq.value))
                        f.write(value_updated)


                    #for item in summary:
                    #    if item.currency in currencies:
                    #        if item.tag in ['TotalCashBalance', 'UnrealizedPnL']:
                    #            delta = round(float(item.value) - float(data_inception[item.currency][item.tag]),2)
                    #            delta_rel = round(delta / float(item.value),2) if float(item.value) != 0.0 else 0.0
                    #            msg = msg + f"{item.tag}: {item.value} {item.currency} Change: {delta}, {delta_rel}%\n"
                    logging.info(msg)
                    send_email_notification(
                        subject="Account summary",
                        message=msg,
                        to_email=os.getenv('TO_EMAIL')
                    )



        except KeyboardInterrupt:
            msg = "🛑 Stopping live trading"
            logging.error(msg)
        except Exception as e:
            error_message = f"Trading system crashed:\n{e}\n{traceback.format_exc()}"
            logging.error(error_message)
            #notifier.pb.push_note("Trading Crash", error_message)
        finally:
            disconnect_ib(ib)
            msg = "🛑 Stopping live trading"
            logging.error(msg)
            #notifier.send("Warning", msg)
            send_email_notification(
                subject="Warning: Live trading stopped",
                message="",
                to_email=os.getenv('TO_EMAIL')
            )

    elif args.routine == 'ml_v1':
        if platform.system() == 'Windows':
            PORT = 4002
        else:
            PORT = 7497
        #ib = IB()
        #ib.connect('127.0.0.1', PORT, clientId=1)

        # Define currency universe
        #currencies = ['EUR', 'USD', 'CHF', 'GBP', 'JPY']

        #forex_pairs = [
        #    (base, quote)
        #    for base in currencies
        #    for quote in currencies
        #    if base != quote
        #]
        # Use a set to avoid duplicates (e.g., EUR/USD and USD/EUR)
        #forex_pairs = list(set(tuple(sorted(pair)) for pair in forex_pairs))

        # Retrieve data for all pairs
        #all_data = []

        #for base, quote in forex_pairs:
        #    try:
        #        df = download_forex_pair(ib, base, quote)
        #        all_data.append(df)
        #        print(f"Downloaded {base}{quote}")
        #    except Exception as e:
        #        print(f"Failed for {base}{quote}: {e}")

        # Combine all into one DataFrame
        #full_data = pd.concat(all_data).reset_index(drop=True)

        # Save or preview
        #full_data.to_csv("forex_data_raw.csv", index=False)
        #print(full_data.head())

        full_data = pd.read_csv("forex_data_raw.csv")

        vol_data = []

        for pair in full_data['pair'].unique():
            df = full_data[full_data['pair'] == pair].copy()
            df = df.sort_values('date')
            df.set_index('date', inplace=True)
            df['vol'] = get_daily_vol(df['close'], span=50)
            df['pair'] = pair
            vol_data.append(df.reset_index())

        # Combine back
        vol_df = pd.concat(vol_data).reset_index(drop=True)

        event_timestamps = {}

        for pair in vol_df['pair'].unique():
            df = vol_df[vol_df['pair'] == pair]
            ts = get_event_timestamps(df, step=6)  # every 6 hours
            event_timestamps[pair] = ts

        PT_MULTIPLIER = 2.0  # Profit target: 2x volatility
        SL_MULTIPLIER = 1.0  # Stop loss: 1x volatility
        HOLDING_PERIOD = 24  # bars (e.g., 24 hours if hourly bars)

        labels = []

        for pair in vol_df['pair'].unique():
            df = vol_df[vol_df['pair'] == pair].copy()
            df['date'] = pd.to_datetime(df['date'])  # ensure datetime
            df = df.sort_values('date')
            df = df.set_index('date')
            df = df.dropna(subset=['close', 'vol'])  # clean up

            # Ensure correct index types
            price_series = df['close']
            price_series.index = pd.to_datetime(price_series.index)

            vol_series = df['vol']
            vol_series.index = pd.to_datetime(vol_series.index)

            for event_time in event_timestamps[pair]:
                label, end_time = apply_triple_barrier(
                    event_time=pd.to_datetime(event_time),
                    price_series=price_series,
                    vol_series=vol_series,
                    pt_mult=PT_MULTIPLIER,
                    sl_mult=SL_MULTIPLIER,
                    horizon=HOLDING_PERIOD
                )
                if label is not None:
                    labels.append({
                        'pair': pair,
                        'event_time': pd.to_datetime(event_time),
                        'end_time': end_time,
                        'label': label
                    })

        labels_df = pd.DataFrame(labels)
        labels_df['side'] = generate_sides(labels_df)
        labels_df['size'] = 1.0  # equal weight for now

        # Meta-label: was the signal correct?
        labels_df['meta_label'] = (labels_df['label'] == labels_df['side']).astype(int)

        labels_df.to_csv("labeled_events.csv", index=False)
        #print(labels_df.head())

        feature_dfs = []

        for pair in vol_df['pair'].unique():
            df = vol_df[vol_df['pair'] == pair].copy()
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date')
            df = df.sort_index()

            df_feat = get_features(df)
            df_feat['pair'] = pair
            feature_dfs.append(df_feat.reset_index())

        # Combine all
        features_df = pd.concat(feature_dfs).dropna().reset_index(drop=True)

        # Ensure types match
        features_df['date'] = pd.to_datetime(features_df['date'])
        labels_df['event_time'] = pd.to_datetime(labels_df['event_time'])

        # Merge features based on pair and event_time
        Xy = pd.merge(
            labels_df,
            features_df,
            left_on=['pair', 'event_time'],
            right_on=['pair', 'date'],
            how='inner'
        ).drop(columns=['date'])

        # Optional: remove any NaNs from rolling features
        Xy = Xy.dropna()


        #One hote encoding of the pairs to make the usable as a feature
        # Look into inter-pair correlation later
        Xy = pd.get_dummies(Xy, columns=['pair'], prefix='pair')
        print(Xy.head())


if __name__ == '__main__':
    main()
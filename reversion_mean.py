import matplotlib.pyplot as plt
from functions import *
from data_aggregation import *
import numpy as np
import sys


def kelly_criterion(returns, sign):
    mean_ret = np.mean(returns)
    var_ret = np.var(returns)
    kelly_fraction = abs(mean_ret) / var_ret / 100.0 if var_ret > 0 else 0
    return max(0, min(kelly_fraction, 1))

def mean_reversion_strategy(granularity, symbol):
    # Download historical stock data
    #data = yf.download(stock_symbol, start=start_date, end=end_date)
    data = load_data(granularity, symbol)
    best_return = 0
    initial_capital = 100.0
    position = 0

    for window in [10,20,50,100,200,300,400]:
        for threshold in [0.1,0.2,0.5,1.0,1.5,2.0,2.5,3.0]:
    #for window in [200]:
    #    for threshold in [1.0]:
            capital = initial_capital
            data['kelly capital'] = 0
            data['bet size'] = 0
            data['trade amount'] = 0
            # Calculate the moving average and standard deviation
            data['Moving Average'] = data['close'].rolling(window=window).mean()
            data['Standard Deviation'] = data['close'].rolling(window=window).std()

            # Calculate upper and lower bands
            data['Upper Band'] = data['Moving Average'] + (data['Standard Deviation'] * threshold)
            data['Lower Band'] = data['Moving Average'] - (data['Standard Deviation'] * threshold)

            # Create signals
            data['Buy Signal'] = np.where(data['close'] < data['Lower Band'], 1, 0)
            data['Sell Signal'] = np.where(data['close'] > data['Upper Band'], -1, 0)

            # Combine signals
            data['Position'] = data['Buy Signal'] + data['Sell Signal']

            # Calculate returns
            data['Market Return'] = data['close'].pct_change()
            data['Strategy Return'] = data['Market Return'] * data['Position'].shift(1)

            # Calculate cumulative returns
            data['Cumulative Market Return'] = (1 + data['Market Return']).cumprod()
            data['Cumulative Strategy Return'] = (1 + data['Strategy Return']).cumprod()

            data = data.reset_index(drop=True)



            for i in range(1,len(data)-1):
                #test = data.iloc[i,'Position']

                if data.loc[i,'Position']!=0:
                    bet_size = kelly_criterion(data.loc[(i-20):i,'Market Return'],np.sign(data.loc[i, 'Position']))
                    trade_amount = bet_size * initial_capital
                    #data['bet size'][i] = bet_size
                    data.loc[i,'bet size'] = bet_size
                    #data['trade amount'][i] = trade_amount
                    data.loc[i,'trade amount'] = trade_amount

                    position = trade_amount / data.loc[i,'close']
                daily_return = trade_amount * data.loc[i, "Position"]*data.loc[i+1,'Market Return'] if position >0 else 0
                capital += daily_return
                data.loc[i+1,'kelly capital'] = capital

            total_return = data['Cumulative Strategy Return'].iloc[-1]
            total_return_kelly = data['kelly capital'].iloc[-2]

            print(f"Window: {window}, Threshold: {threshold}, Return: {total_return}, Kelly return: {total_return_kelly}")
            if total_return > best_return:
                best_data = data.copy()
                best_return = total_return
                best_window = window
                best_threshold = threshold


    # Plot the results
    #fig, ax1 = plt.subplots()
    #ax1.plot(best_data['Cumulative Market Return'], label='Market Return', color='blue')
    #ax1.plot(best_data['Cumulative Strategy Return'], label='Strategy Return', color='orange')
    #ax1.set_ylabel("Cumulative Returns")
    #ax1.set_xlabel("Date")
    #ax2 = ax1.twinx()
    #ax2.plot(best_data['Moving Average'], label='Moving Average'+f'{best_window}', color='grey', linestyle='--')
    #ax2.plot(best_data['close'], label=f'{symbol}', color='black')
    #ax2.set_ylabel(f'{symbol}')
    #plt.figure(figsize=(14, 7))
    #plt.plot(data['Cumulative Market Return'], label='Market Return', color='blue')
    #plt.plot(data['Cumulative Strategy Return'], label='Strategy Return', color='orange')
    #plt.plot(data['Moving Average'], label='Moving Average', color='grey', linestyle='--')
    #plt.plot(data['Moving Average'], label='Moving Average', color='grey', linestyle='--')
    #plt.title(f'Mean Reversion Strategy vs Market Return for {symbol}')
    #plt.xlabel('Date')
    #plt.ylabel('Cumulative Returns')
    #plt.legend()
    #plt.grid()
    #plt.show()
    print(f"Best Window: {best_window}, Best threshold: {best_threshold}, Best return: {best_return}")

    return data


def pairwise_mean_reversion_strategy(granularity, c1,c2):

    data_1 = load_data(granularity, c1)
    data_2 = load_data(granularity,c2)
    if c1[0:2] == c2[0:2]:
        correlation = 1
    elif (c1[0:2]== c2[3:5]) or (c1[3:5]== c2[0:2]):
        correlation = -1
    else:
        print("Error, no common currency found")
        sys.exit()
    best_return = 0
    initial_capital = 100.0
    position = 0

    #for window in [10,20,50,100,200,300,400]:
    #    for threshold in [0.1,0.2,0.5,1.0,1.5,2.0,2.5,3.0]:
    for window in [200]:
        for threshold in [1.0]:
            capital = initial_capital

            # Calculate the moving average and standard deviation
            data_1['Moving Average'] = data_1['close'].rolling(window=window).mean()
            data_1['Standard Deviation'] = data_1['close'].rolling(window=window).std()
            data_2['Moving Average'] = data_2['close'].rolling(window=window).mean()
            data_2['Standard Deviation'] = data_2['close'].rolling(window=window).std()

            # Calculate upper and lower bands
            data_1['Upper Band'] = data_1['Moving Average'] + (data_1['Standard Deviation'] * threshold)
            data_1['Lower Band'] = data_1['Moving Average'] - (data_1['Standard Deviation'] * threshold)
            data_2['Upper Band'] = data_2['Moving Average'] + (data_2['Standard Deviation'] * threshold)
            data_2['Lower Band'] = data_2['Moving Average'] - (data_2['Standard Deviation'] * threshold)

            # Create signals
            data_1['Buy Signal'] = np.where(data_1['close'] < data_1['Lower Band'], 1, 0)
            data_1['Sell Signal'] = np.where(data_1['close'] > data_1['Upper Band'], -1, 0)
            data_2['Buy Signal'] = np.where(data_2['close'] < data_2['Lower Band'], 1*correlation, 0)
            data_2['Sell Signal'] = np.where(data_2['close'] > data_2['Upper Band'], -1*correlation, 0)

            # Combine signals
            data_1['Position'] = data_1['Buy Signal'] + data_1['Sell Signal']
            data_2['Position'] = data_2['Buy Signal'] + data_2['Sell Signal']

            #Merge data sets
            data = data_1.merge(data_2[["date", "Position"]], on="date", how="inner")
            data["Position"] = np.where(data["Position_x"] == data["Position_y"], data["Position_x"], 0)

            # Calculate returns
            data['Market Return'] = data['close'].pct_change()
            data['Strategy Return'] = data['Market Return'] * data['Position'].shift(1)

            # Calculate cumulative returns
            data['Cumulative Market Return'] = (1 + data['Market Return']).cumprod()
            data['Cumulative Strategy Return'] = (1 + data['Strategy Return']).cumprod()

            data = data.reset_index(drop=True)

            data['kelly capital'] = 0
            data['bet size'] = 0
            data['trade amount'] = 0

            for i in range(1,len(data)-1):
                #test = data.iloc[i,'Position']

                if data.loc[i,'Position']!=0:
                    bet_size = kelly_criterion(data.loc[(i-20):i,'Market Return'],np.sign(data.loc[i, 'Position']))
                    trade_amount = bet_size * initial_capital
                    #data['bet size'][i] = bet_size
                    data.loc[i,'bet size'] = bet_size
                    #data['trade amount'][i] = trade_amount
                    data.loc[i,'trade amount'] = trade_amount

                    position = trade_amount / data.loc[i,'close']
                daily_return = trade_amount * data.loc[i, "Position"]*data.loc[i+1,'Market Return'] if position >0 else 0
                capital += daily_return
                data.loc[i+1,'kelly capital'] = capital

            total_return = data['Cumulative Strategy Return'].iloc[-1]
            total_return_kelly = data['kelly capital'].iloc[-2]

            print(f"Window: {window}, Threshold: {threshold}, Return: {total_return}, Kelly return: {total_return_kelly}")
            if total_return > best_return:
                best_data = data.copy()
                best_return = total_return
                best_window = window
                best_threshold = threshold
    print(f"Best Window: {best_window}, Best threshold: {best_threshold}, Best return: {best_return}")
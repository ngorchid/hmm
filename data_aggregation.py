import pandas as pd
import os
from polygon import RESTClient
import tradermade as tm
import hashlib
import glob
from  datetime import datetime
from dateutil.relativedelta import relativedelta
import calendar
from pathlib import Path
from dotenv import load_dotenv
#import yfinance as yf

load_dotenv()

#DATA_DIR = r"C:\Users\nicolas.greiner\OneDrive - MMC\Documents\Personal\ts\trading_signals\input_data"
DATA_DIR = r"/Users/greiner/aktien/trading/trading_signals/input_data"
STOCK_FILE = os.path.join(DATA_DIR, "Stocklist.xlsx")
HASH_FILE = os.path.join(DATA_DIR, "last_hashes.txt")
API_KEY_POLYGON = os.getenv("API_KEY_POLYGON")
API_KEY_TRADERMADE = os.getenv("API_KEY_TRADERMADE")

def fetch_forex_data(api_key, currency, start_date, end_date,    interval, fields=["open", "high", "low", "close"]):

   # Set API key
   tm.set_rest_api_key(api_key)

   # Fetch the data
   data = tm.timeseries(currency=currency, start=start_date, end=end_date, interval=interval, fields=fields)


   # Convert data directly to DataFrame
   df = pd.DataFrame(data)

   # Convert 'date' column to datetime
   df["date"] = pd.to_datetime(df["date"])

   # Set 'date' as the index
   df.set_index("date", inplace=True)

   return df


def update_data():
    fx_list = ['USDJPY', 'USDCHF', 'EURUSD', 'GBPUSD', 'EURGBP', "EURCHF", 'EURJPY']
    granularity_list = ['daily', 'hourly']#, 'hourly']
    for fx in fx_list:
        for granularity in granularity_list:
            pattern = fx+'*'+granularity+'*.csv'
            matched_files = glob.glob(os.path.join(DATA_DIR, pattern))
            filtered = [item for item in matched_files if "merged" not in item]
            if granularity == 'daily':
                years = [name[len(name)-14:len(name)-10] for name in filtered]
                years = [int(s) for s in years]
                if len(years) == 0:
                    years=[2015]
                years = sorted(years)
                for i in range(years[-1],datetime.now().year+1):
                    print('Updating ', fx, ' ',granularity,' ', i)
                    latest_file = fx + '_' + str(i) + '_' + granularity + '.csv'
                    latest_file = Path(os.path.join(DATA_DIR,latest_file))
                    start_date = str(i)+'-01-01'
                    if i == datetime.now().year:
                        end_date = datetime.now().strftime("%Y-%m-%d")
                    else:
                        end_date = str(i)+'-12-31'
                    fx_data = fetch_forex_data(API_KEY_TRADERMADE, fx, start_date,end_date, granularity)
                    fx_data.to_csv(latest_file)
            elif granularity == 'hourly':
                months = [name[len(name) - 21:len(name) - 11] for name in filtered]
                today = datetime.today()
                if len(months)==0:
                    twelve_months_ago = today - relativedelta(months=12)
                    start_date = twelve_months_ago
                else:
                    dates = [datetime.strptime(date, "%Y-%m-%d") for date in months]
                    dates.sort()
                    start_date = dates[-1]
                    if start_date.day >1:
                        start_date = start_date.replace(day=1)
                        start_date = start_date + relativedelta(months=1)
                last_day = calendar.monthrange(start_date.year, start_date.month)[1]
                end_date = start_date.replace(day=last_day)
                break_condition = False
                while True:
                    print('Updating ', fx, ' ', granularity, ' ', start_date.strftime("%Y-%m-%d"))
                    latest_file = fx + '_' + start_date.strftime("%Y-%m-%d") + '_' + granularity + '.csv'
                    latest_file = Path(os.path.join(DATA_DIR,latest_file))
                    start_date_str = start_date.strftime("%Y-%m-%d")
                    if end_date >= today:
                        end_date = today-relativedelta(days=1)
                        break_condition = True
                    end_date_str = end_date.strftime("%Y-%m-%d")
                    fx_data = fetch_forex_data(API_KEY_TRADERMADE, fx, start_date_str,end_date_str, granularity)
                    fx_data.to_csv(latest_file)
                    start_date = start_date + relativedelta(months=1)
                    start_date = start_date.replace(day=1)
                    last_day = calendar.monthrange(start_date.year, start_date.month)[1]
                    end_date = start_date.replace(day=last_day)
                    if break_condition:
                        break





#def fetch_stock_data(symbol, start_date, end_date):
#    """
#    Fetch historical stock data from Yahoo Finance.
#    """
#    return yf.download(symbol, start=start_date, end=end_date)

def load_data(granularity, symbol):
    file_name = os.path.join(DATA_DIR, symbol+'_'+granularity+'_merged_output.csv')
    #file_name = os.path.join(DATA_DIR, "USDCHF_2017_daily.csv")
    df = pd.read_csv(file_name)
    df.dropna(inplace=True)
    return df

def get_stock_data():
    print("Retrieving stock data")
    input_file = pd.ExcelFile(STOCK_FILE)
    client = RESTClient(api_key=API_KEY_POLYGON)
    sheet_names = input_file.sheet_names
    ticker = "AAPL"

    # List Aggregates (Bars)
    aggs = []
    for a in client.list_aggs(ticker=ticker, multiplier=1, timespan="minute", from_="2023-01-01", to="2023-06-13",
                              limit=50000):
        aggs.append(a)

#    for sheet_name in ["SP500"]:#sheet_names:
#        stocklist = pd.read_excel(input_file, sheet_name=sheet_name)


import pandas as pd
import os
import hashlib


def file_hash(filename):
    """Compute the hash of a file."""
    hash_md5 = hashlib.md5()
    with open(filename, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def read_last_hashes(filename):
    """Read the last hashes from a file."""
    try:
        with open(filename, 'r') as f:
            return f.read().strip().split(',')
    except FileNotFoundError:
        return []  # Return an empty list if the file does not exist


def write_last_hashes(filename, hashes):
    """Write the last hashes to a file."""
    with open(filename, 'w') as f:
        f.write(','.join(hashes))


def append_datasets(input_files, output_file, last_hashes):
    # Calculate current file hashes
    current_hashes = [file_hash(file) for file in input_files]

    # Check if output file exists
    output_exists = os.path.exists(output_file)

    # If the output file does not exist or any hash has changed, perform the append
    if not output_exists or len(last_hashes) == 0 or len(current_hashes) != len(last_hashes) or any(current_hash != last_hash for current_hash, last_hash in zip(current_hashes, last_hashes)):
        print("Input files have changed or output file is missing. Appending datasets...")

        # Create an empty list to hold DataFrames
        dataframes = []

        # Read each dataset and append to the list
        for file in input_files:
            df = pd.read_csv(file)
            dataframes.append(df)

        # Concatenate all DataFrames
        appended_df = pd.concat(dataframes, ignore_index=True)

        # Write the appended dataset to the output file
        appended_df.to_csv(output_file,mode='w', index=False)

        # Save the current hashes for future reference
        write_last_hashes(HASH_FILE, current_hashes)
    else:
        print("No changes detected in input files and output file exists. No append needed.")



def list_files(folder_path, granularity, name):
    """Return a list of files containing granularity in their filename."""
    files = []

    # Iterate over the files in the specified folder
    for filename in os.listdir(folder_path):
        # Check if granularity is in the filename
        if granularity in filename and name in filename and "output" not in filename:
            files.append(os.path.join(DATA_DIR,filename))

    return files



def aggregate_data(granularity, name, HASH_FILE):
    input_files = list_files(DATA_DIR, granularity, name)

    output_file = os.path.join(DATA_DIR,name+'_'+granularity+'_merged_output.csv')

    # Read the last hashes from the file
    last_hashes = read_last_hashes(HASH_FILE)

    # Perform the merge and check for changes
    append_datasets(input_files, output_file, last_hashes)


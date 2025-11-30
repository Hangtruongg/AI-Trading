"""
This scipt downloads historical OHLCV data for cryptocurrency symbols from Alpaca Market Data API
(https://docs.alpaca.markets/docs/sdks-and-tools) for a configured. It reads API credentials and parameters
(data path, start/end dates) from YAML files, retrieves

Inputs:
- YAML configs: API keay, data path and date range

Outputs: 

Requirements:
- Packages: alpaca-py, pandas, pyyaml, pyarrow
"""

from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.trading.requests import GetCalendarRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.requests import CryptoBarsRequest
import yaml
import os
from datetime import datetime

# Load keys.yaml file 
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KEY_DIR = os.path.join(BASE_DIR, "../../conf/keys.yaml")
PARAM_DIR = os.path.join(BASE_DIR, "../../conf/params.yaml")

DATA_DIR = os.path.join(BASE_DIR, "../../data")
os.makedirs(DATA_DIR, exist_ok=True)
csv_BTCpairs_1day = os.path.join(DATA_DIR, "01_BTCPairs_Alpaca_OHLCV_1Day_data.csv")
csv_BTCpairs_5mins = os.path.join(DATA_DIR, "01_BTCPairs_Alpaca_OHLCV_5Mins_data.csv")
csv_BTCpairs_15mins = os.path.join(DATA_DIR, "01_BTCPairs_Alpaca_OHLCV_15Mins_data.csv")
csv_USDTpairs_1day = os.path.join(DATA_DIR, "01_USDTPairs_Alpaca_OHLCV_1Day_data.csv")
csv_USDTpairs_5mins = os.path.join(DATA_DIR, "01_USDTPairs_Alpaca_OHLCV_5Mins_data.csv")
csv_USDT_pairs_15mins = os.path.join(DATA_DIR, "01_USDTPairs_Alpaca_OHLCV_15Mins_data.csv")


# Load API credentials from YAML configuration file
with open(KEY_DIR, 'r') as file:
    keys = yaml.safe_load(file)
API_KEY = keys['APCA_KEYS']['APCA_API_KEY_ID']
SECRET_KEY = keys['APCA_KEYS']['APCA_API_SECRET_KEY']

# Load data acquisition parameters from YAML configuration file
with open(PARAM_DIR, 'r') as file:
    params = yaml.safe_load(file)
START_DATE = datetime.strptime(params['DATA_ACQUISITON']['START_DATE'], "%Y-%m-%d")
END_DATE = datetime.strptime(params['DATA_ACQUISITON']['END_DATE'], "%Y-%m-%d")

# Crypto historical data client does not require api key but authenticating will increase data rate limit
# initialize the Alpaca client with API credentials
client = CryptoHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)

# Crypto Indicators (BASE/QUOTE)
BTCindicators = ["BCH/BTC", "ETH/BTC", "LINK/BTC", "LTC/BTC", "MATIC/BTC", "SOL/BTC", "UNI/BTC"]

USDTindicators = ["AAVE/USDT", "ALGO/USDT", "BCH/USDT", "BTC/USDT",
                  "DAI/USDT", "ETH/USDT", "LINK/USDT", "LTC/USDT",
                  "NEAR/USDT", "PAXG/USDT", "SOL/USDT", "TRX/USDT", 
                  "UNI/USDT"]

USDindicators = ["AAVE/USD", "ALGO/USD", "BAT/USD", "BTC/USD",
                 "BTC/USD", "DAI/USD", "ETH/USD", "GRT/UST",
                 "LINK/USD", "LTC/USD", "MATIC/USD", "MKR/USD",
                 "NEAR/USD", "PAXG/USD", "SHIB/USD", "SOL/USD",
                 "TRX/USD", "UNI/USD", "USD/USDT", "WBTC/USD"]

# define request
request_params = CryptoBarsRequest(
    symbol_or_symbols=BTCindicators,
    timeframe=TimeFrame(5, TimeFrameUnit.Minute),
    start=START_DATE,
    end=END_DATE
)

bars = client.get_crypto_bars(request_params)

# convert to dataframe
Crypto_to_dataframe = bars.df
Alpaca_OHLCV_data = Crypto_to_dataframe.reset_index()
Alpaca_OHLCV_data.to_csv(csv_BTCpairs_5mins, index=False)


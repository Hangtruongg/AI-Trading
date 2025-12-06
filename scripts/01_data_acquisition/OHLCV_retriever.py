from alpaca.data.historical import CryptoHistoricalDataClient
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
from alpaca.data.requests import CryptoBarsRequest
import yaml
import os
from datetime import datetime

# ================================
#  Load Configs
# ================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
KEY_DIR = os.path.join(BASE_DIR, "../../conf/keys.yaml")
PARAM_DIR = os.path.join(BASE_DIR, "../../conf/params.yaml")

DATA_DIR = os.path.join(BASE_DIR, "../../data")
LARGE_DATA_DIR = os.path.join(BASE_DIR, "../../data/large_data")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(LARGE_DATA_DIR, exist_ok=True)

# Load API keys
with open(KEY_DIR, "r") as file:
    keys = yaml.safe_load(file)

API_KEY = keys["APCA_KEYS"]["APCA_API_KEY_ID"]
SECRET_KEY = keys["APCA_KEYS"]["APCA_API_SECRET_KEY"]

# Load Start/End Date
with open(PARAM_DIR, "r") as file:
    params = yaml.safe_load(file)

START_DATE = datetime.strptime(params["DATA_ACQUISITON"]["START_DATE"], "%Y-%m-%d")
END_DATE   = datetime.strptime(params["DATA_ACQUISITON"]["END_DATE"],   "%Y-%m-%d")

client = CryptoHistoricalDataClient(api_key=API_KEY, secret_key=SECRET_KEY)

# ================================
#  Symbols & Timeframes
# ================================

BTC_PAIRS = [
    "USDT/BTC",
    "BCH/BTC",
    "ETH/BTC",
    "LTC/BTC",
    "SOL/BTC",
    "XRP/BTC",
    "TRX/BTC",
]

USDT_PAIRS = [
    "BTC/USDT",
    "BCH/USDT",
    "ETH/USDT",
    "LTC/USDT",
    "SOL/USDT",
    "XRP/USDT",
    "TRX/USDT",
]

TIMEFRAMES = [
    ("15 minutes",  TimeFrame(15, TimeFrameUnit.Minute), "15Mins", False),
    ("30 minutes",  TimeFrame(30, TimeFrameUnit.Minute), "30Mins", False),
    ("60 minutes",  TimeFrame(60, TimeFrameUnit.Minute), "60Mins", False),

    ("4 hours",     TimeFrame(240, TimeFrameUnit.Minute), "240Mins", False),
    ("8 hours",     TimeFrame(480, TimeFrameUnit.Minute), "480Mins", False),
    ("12 hours",    TimeFrame(720, TimeFrameUnit.Minute), "720Mins", False),
    ("16 hours",    TimeFrame(960, TimeFrameUnit.Minute), "960Mins", False),
    ("20 hours",    TimeFrame(1200, TimeFrameUnit.Minute),"1200Mins", False),

    ("1 day",       TimeFrame(1,  TimeFrameUnit.Day),     "1Day",   True),
]


# ================================
#  Helper functions
# ================================

def tf(minutes: int):
    return TimeFrame(minutes, TimeFrameUnit.Minute)

def build_output_path(minutes: int):
    filename = f"01_USDTpairs_OHLCV_{minutes}Mins.csv"
    return os.path.join(LARGE_DATA_DIR, filename)

# ================================
#  Fetch Function
# ================================

def fetch_ohlcv(minutes: int):
    print(f"\nFetching OHLCV for timeframe: {minutes} minutes")

    request_params = CryptoBarsRequest(
        symbol_or_symbols=USDT_PAIRS,
        timeframe=tf(minutes),
        start=START_DATE,
        end=END_DATE,
    )

    bars = client.get_crypto_bars(request_params)
    df = bars.df.reset_index()

    output_path = build_output_path(minutes)
    df.to_csv(output_path, index=False)

    print(f"Saved → {output_path}")


# ================================
#  MAIN LOOP
# ================================

def main():

    # NEW FUNCTIONALITY:
    for minutes in INTRADAY_TIMEFRAMES:
        fetch_ohlcv(minutes)

    # -------------------------------------------
    # OLD BEHAVIOR KEPT HERE (commented out)
    # -------------------------------------------

if __name__ == "__main__":
    main()

import pandas as pd
import numpy as np
import os
from ta.trend import EMAIndicator, MACD
from ta.momentum import RSIIndicator, StochRSIIndicator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import OnBalanceVolumeIndicator

# config
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "../../data")
LARGE_DATA_DIR = os.path.join(BASE_DIR, "../../data/large_data")
IMAGE_DIR = os.path.join(BASE_DIR, "../../images/03_features_plotting")
IMAGE_DIR_ORG = os.path.join(BASE_DIR, "../../images")
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR_ORG, exist_ok=True)

# Pairs with enough data 
BTC_PAIRS = ["ETH/BTC", "LTC/BTC", "SOL/BTC"]
USDT_PAIRS = ["BTC/USDT", "ETH/USDT", "LTC/USDT", "SOL/USDT"]

# Base timeframes
TIMEFRAMES = ["15m", "1h", "4h", "1d"] #extended as needed

TIMEFRAME_LABELS = {
    "15m": "15Mins",
    "1h": "60Mins",
    "4h": "240Mins",
    "1d": "1Day"
}

# Mapping timeframe strings to pandas offset aliases
TIMEFRAME_OFFSETS = {
    "15m": "15T",
    "1h": "1H",
    "4h": "4H",
    "1d": "1D"
}

# Pandas Dataframe from fetched data (csv file). Load function
def load_ohlcv(pair, timeframe):
    """
    Load OHLCV CSV from large_data directory
    """
    pair_type = "BTCpairs" if "BTC" in pair else "USDTpairs"
    label = TIMEFRAME_LABELS[timeframe]
    filename = f"01_{pair_type}_OHLCV_{label}.csv"
    filepath = os.path.join(LARGE_DATA_DIR, filename)

    if not os.path.exists(filepath):
        print(f"Warning: {filepath} does not exist. Skipping {pair} {timeframe}")
        return None
    
    df = pd.read_csv(filepath, parse_dates=['timestamp'])
    df.set_index('timestamp', inplace=True)

    # filter column 
    required_cols = ['open', 'high', 'low', 'close', 'volume', 'trade_count', 'vwap']
    df = df[required_cols]

    return df

# Compute indicators for a single pair and timeframe
def compute_features(df, pair, timeframe):
    features = pd.DataFrame(index=df.index)

    # OHLCV features
    features[f"{pair}_open_{timeframe}"] = df["open"]
    features[f"{pair}_high_{timeframe}"] = df["high"]
    features[f"{pair}_low_{timeframe}"] = df["low"]
    features[f"{pair}_close_{timeframe}"] = df["close"]
    features[f"{pair}_volume_{timeframe}"] = df["volume"]
    features[f"{pair}_vwap_{timeframe}"] = df["vwap"]
    features[f"{pair}_trade_count_{timeframe}"] = df["trade_count"]

    # Trend
    features[f"{pair}_EMA9_{timeframe}"] = EMAIndicator(df['close'], window=9).ema_indicator()
    features[f"{pair}_EMA21_{timeframe}"] = EMAIndicator(df['close'], window=21).ema_indicator()
    features[f"{pair}_EMA50_{timeframe}"] = EMAIndicator(df['close'], window=50).ema_indicator()
    
    macd = MACD(df['close'], window_slow=26, window_fast=12, window_sign=9)
    features[f"{pair}_MACD_{timeframe}"] = macd.macd()
    features[f"{pair}_MACD_signal_{timeframe}"] = macd.macd_signal()
    
    # Momentum
    features[f"{pair}_RSI14_{timeframe}"] = RSIIndicator(df['close'], window=14).rsi()
    
    # Volatility
    features[f"{pair}_ATR14_{timeframe}"] = AverageTrueRange(df['high'], df['low'], df['close'], window=14).average_true_range()
    bb = BollingerBands(df['close'], window=20, window_dev=2)
    features[f"{pair}_BB_high_{timeframe}"] = bb.bollinger_hband()
    features[f"{pair}_BB_low_{timeframe}"]  = bb.bollinger_lband()
    
    # Volume
    features[f"{pair}_OBV_{timeframe}"] = OnBalanceVolumeIndicator(df['close'], df['volume']).on_balance_volume()
    
    # Returns
    # features[f"{pair}_return1_{timeframe}"] = df['close'].pct_change(1)
    # features[f"{pair}_return5_{timeframe}"] = df['close'].pct_change(5)

    features[f"{pair}_logret1_{timeframe}"] = np.log(df["close"] / df["close"].shift(1))
    features[f"{pair}_logret5_{timeframe}"] = np.log(df["close"] / df["close"].shift(5))
    
    return features

# build ML-ready dataset from multiple pairs and timeframes
def build_dataset(pairs, timeframes, base_timeframe="15m"):
    """
    Build ML-ready dataset from multiple pairs and multiple timeframes
    """
    # Start with empty dataframe
    master_df = pd.DataFrame()
    
    for tf in timeframes:
        tf_dfs = []
        for pair in pairs:
            try:
                df = load_ohlcv(pair, tf)
                if df is None:
                    continue
                feat_df = compute_features(df, pair.replace("/", ""), tf)

                # Resample/align to base timeframe
                feat_df = feat_df.resample(TIMEFRAME_OFFSETS[base_timeframe]).last().ffill()
                tf_dfs.append(feat_df)
            except Exception as e:
                print(f"Skipping {pair} {tf} due to error: {e}")
                continue
        
        # Merge all features for this timeframe
        if tf_dfs:
            tf_features = pd.concat(tf_dfs, axis=1)
            if master_df.empty:
                master_df = tf_features
            else:
                master_df = master_df.join(tf_features, how="outer")
    
    # Forward fill missing values
    master_df = master_df.ffill().dropna()

    # Target column: predict next 15-min return of BTC/USDT
    target_coins = ["BTCUSDT", "ETHUSDT", "LTCUSDT", "SOLUSDT"]

    for coin in target_coins:
        # master_df[f"{coin}_target_return_15m"] = master_df[f"{coin}_return1_15m"].shift(-1)
        # master_df[f"{coin}_target_up_15m"] = (master_df[f"{coin}_target_return_15m"] > 0).astype(int)

        master_df[f"{coin}_target_logret_15m"] = master_df[f"{coin}_logret1_15m"].shift(-1)

    
    # Drop last row with NaN target
    master_df = master_df.dropna()
    return master_df

# ==============================
# Main Execution
# ==============================

if __name__ == "__main__":
    # Combine BTC & USDT pairs
    all_pairs = BTC_PAIRS + USDT_PAIRS
    
    # Build the dataset
    dataset = build_dataset(all_pairs, TIMEFRAMES, base_timeframe="15m")
    
    # Optionally, save dataset
    dataset.to_csv(os.path.join(LARGE_DATA_DIR, "03_crypto_ml_dataset.csv"))
    
    print("Dataset ready!")
    print(dataset.head())


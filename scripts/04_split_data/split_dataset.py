import os
import pandas as pd
import numpy as np

# config
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "../../data")
LARGE_DATA_DIR = os.path.join(BASE_DIR, "../../data/large_data")
SPLIT_DATA_DIR = os.path.join(BASE_DIR, "../../data/split_data")
IMAGE_DIR = os.path.join(BASE_DIR, "../../images/03_features_plotting")
IMAGE_DIR_ORG = os.path.join(BASE_DIR, "../../images")
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR_ORG, exist_ok=True)
DATASET_FILE = os.path.join(LARGE_DATA_DIR, "03_crypto_ml_dataset.csv")

TRAIN_FILE = "train.csv"
VAL_FILE   = "val.csv"
TEST_FILE  = "test.csv"

# Ratios for splits
TRAIN_RATIO = 0.7
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15 

# pairs
BTC_PAIRS = ["ETH/BTC", "LTC/BTC", "SOL/BTC"]
USDT_PAIRS = ["BTC/USDT", "ETH/USDT", "LTC/USDT", "SOL/USDT"]

# Load dataset
df = pd.read_csv(DATASET_FILE, parse_dates=["timestamp"])
df.set_index("timestamp", inplace=True)

# Detect regimes
pairs = ["ETHBTC", "LTCBTC", "SOLBTC", "BTCUSDT", "ETHUSDT", "LTCUSDT", "SOLUSDT"]
timeframe = "15m"
WINDOW = 200  # rolling window for z-score normalization (rough 50 hours)

for p in pairs:
    close_col = f"{p}_close_{timeframe}"
    
    df["SMA200"] = df[close_col].rolling(200).mean()
    df["regime"] = np.where(df[close_col] > df["SMA200"], "bull", "bear")
    df["regime"] = df["regime"].shift(3).ffill()

# identify consecutive regime blocks
df["regime_block"] = (df["regime"] != df["regime"].shift(1)).cumsum()

IGNORE_COLS = ["regime", "regime_block", "SMA200"]
FEATURE_COLUMNS = [col for col in df.columns if "target" not in col and col not in IGNORE_COLS]

def rolling_zscore(series, window):
    return (series - series.rolling(window).mean()) / series.rolling(window).std()

for col in FEATURE_COLUMNS:
    df[col] = rolling_zscore(df[col], WINDOW)

df = df.replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=FEATURE_COLUMNS)

blocks = df.groupby("regime_block")

# Allocate blocks to train/val/test
train_idx = []
val_idx = []
test_idx = []


total_len = len(df)
target_train = total_len * TRAIN_RATIO
target_val   = total_len * VAL_RATIO

current_train = 0
current_val   = 0

for block_id, block_df in blocks:
    block_len = len(block_df)

    if current_train < target_train:
        train_idx.extend(block_df.index)
        current_train += block_len
    elif current_val < target_val:
        val_idx.extend(block_df.index)
        current_val += block_len
    else:
        test_idx.extend(block_df.index)

# Build final splits
train_df = df.loc[train_idx]
val_df   = df.loc[val_idx]
test_df  = df.loc[test_idx]

# Save
train_df.to_csv(os.path.join(SPLIT_DATA_DIR, "train.csv"))
val_df.to_csv(os.path.join(SPLIT_DATA_DIR, "val.csv"))
test_df.to_csv(os.path.join(SPLIT_DATA_DIR, "test.csv"))

print("Train:", len(train_df), "Bull:", sum(train_df["regime"]=="bull"), "Bear:", sum(train_df["regime"]=="bear"))
print("Val:  ", len(val_df),   "Bull:", sum(val_df["regime"]=="bull"),   "Bear:", sum(val_df["regime"]=="bear"))
print("Test: ", len(test_df),  "Bull:", sum(test_df["regime"]=="bull"),  "Bear:", sum(test_df["regime"]=="bear"))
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

WINDOW = 200

def rolling_zscore(series, window):
    roll_mean = series.rolling(window=window, min_periods=window).mean()
    roll_std  = series.rolling(window=window, min_periods=window).std()
    return (series - roll_mean) / roll_std

# -------------------------------
# 1) Load dataset
# -------------------------------
df = pd.read_csv(DATASET_FILE, parse_dates=["timestamp"])
df = df.sort_values("timestamp")
df.set_index("timestamp", inplace=True)

# -------------------------------
# 2) Split by timestamp
# -------------------------------
total_len = len(df)
train_end = int(total_len * TRAIN_RATIO)
val_end   = int(total_len * (TRAIN_RATIO + VAL_RATIO))

train_df = df.iloc[:train_end]
val_df   = df.iloc[train_end:val_end]
test_df  = df.iloc[val_end:]

# -------------------------------
# 3) Identify features & targets
# -------------------------------
IGNORE_COLS = []
FEATURE_COLUMNS = [col for col in df.columns if "target" not in col]
TARGET_COLUMNS  = [col for col in df.columns if "target" in col]


# -------------------------------
# 4) Normalize TRAIN using rolling z-score
# -------------------------------
train_df = train_df.copy()

for col in FEATURE_COLUMNS:
    train_df[col] = rolling_zscore(train_df[col], WINDOW)

train_df = train_df.replace([np.inf, -np.inf], np.nan)
train_df = train_df.dropna(subset=FEATURE_COLUMNS)

# -------------------------------
# 5) Compute FINAL train mean/std
# -------------------------------
train_stats = {
    col: {
        "mean": train_df[col].mean(),
        "std":  train_df[col].std()
    } 
    for col in FEATURE_COLUMNS
}

# -------------------------------
# 6) Normalize VAL + TEST using TRAIN stats
# -------------------------------
def normalize_with_train_stats(split_df, train_stats):
    df2 = split_df.copy()
    for col in FEATURE_COLUMNS:
        df2[col] = (df2[col] - train_stats[col]["mean"]) / train_stats[col]["std"]
    df2 = df2.replace([np.inf, -np.inf], np.nan)
    df2 = df2.dropna(subset=FEATURE_COLUMNS)
    return df2

val_df  = normalize_with_train_stats(val_df, train_stats)
test_df = normalize_with_train_stats(test_df, train_stats)

# -------------------------------
# 7) Save splits
# -------------------------------
os.makedirs(SPLIT_DATA_DIR, exist_ok=True)

train_df.to_csv(os.path.join(SPLIT_DATA_DIR, TRAIN_FILE))
val_df.to_csv(os.path.join(SPLIT_DATA_DIR, VAL_FILE))
test_df.to_csv(os.path.join(SPLIT_DATA_DIR, TEST_FILE))

print("Train:", len(train_df))
print("Val:",   len(val_df))
print("Test:",  len(test_df))
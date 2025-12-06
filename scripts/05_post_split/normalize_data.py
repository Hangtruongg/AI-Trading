from sklearn.preprocessing import StandardScaler
import pandas as pd
import os

#config
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "../../data")
LARGE_DATA_DIR = os.path.join(BASE_DIR, "../../data/large_data")
SPLIT_DATA_DIR = os.path.join(BASE_DIR, "../../data/split_data")
IMAGE_DIR = os.path.join(BASE_DIR, "../../images/03_features_plotting")
IMAGE_DIR_ORG = os.path.join(BASE_DIR, "../../images")
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR_ORG, exist_ok=True)
DATASET_FILE = os.path.join(LARGE_DATA_DIR, "03_crypto_ml_dataset.csv")

TRAIN_FILE = os.path.join(SPLIT_DATA_DIR, "train.csv")
VAL_FILE   = os.path.join(SPLIT_DATA_DIR, "val.csv")
TEST_FILE  = os.path.join(SPLIT_DATA_DIR, "test.csv")

TRAIN_SCALED_FILE = os.path.join(SPLIT_DATA_DIR, "train_scaled.csv")
VAL_SCALED_FILE   = os.path.join(SPLIT_DATA_DIR, "val_scaled.csv")
TEST_SCALED_FILE  = os.path.join(SPLIT_DATA_DIR, "test_scaled.csv")
SCALER_PATH = os.path.join(LARGE_DATA_DIR, "05_feature_scaler.pkl")

# Read csv files
train_df = pd.read_csv(TRAIN_FILE, parse_dates=["timestamp"])
train_df.set_index("timestamp", inplace=True)
val_df = pd.read_csv(VAL_FILE, parse_dates=["timestamp"])
val_df.set_index("timestamp", inplace=True)
test_df = pd.read_csv(TEST_FILE, parse_dates=["timestamp"])
test_df.set_index("timestamp", inplace=True)


FEATURE_COLUMNS = [col for col in train_df.columns if "target" not in col]

scaler = StandardScaler()

# Fit ONLY on training features
scaler.fit(train_df[FEATURE_COLUMNS])

# Transform sets
train_df[FEATURE_COLUMNS] = scaler.transform(train_df[FEATURE_COLUMNS])
val_df[FEATURE_COLUMNS]   = scaler.transform(val_df[FEATURE_COLUMNS])
test_df[FEATURE_COLUMNS]  = scaler.transform(test_df[FEATURE_COLUMNS])

# Save
train_df.to_csv(os.path.join(SPLIT_DATA_DIR, TRAIN_SCALED_FILE))
val_df.to_csv(os.path.join(SPLIT_DATA_DIR, VAL_SCALED_FILE))
test_df.to_csv(os.path.join(SPLIT_DATA_DIR, TEST_SCALED_FILE))

# Also save the scaler for inference
import joblib
joblib.dump(scaler, SCALER_PATH)


print(f"Scaler saved to: {SCALER_PATH}")
import numpy as np
import os
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
import torch.nn as nn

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
POST_SPLIT_DIR = os.path.join(BASE_DIR, "../../data/post_split_data")
os.makedirs(POST_SPLIT_DIR, exist_ok=True)
MODEL_DIR = os.path.join(BASE_DIR, "../../models")
os.makedirs(MODEL_DIR, exist_ok=True)
MODEL_PATH = os.path.join(MODEL_DIR, "07_02_LSTM.pt")

TRAIN_FILE = os.path.join(SPLIT_DATA_DIR, "train.csv")
VAL_FILE   = os.path.join(SPLIT_DATA_DIR, "val.csv")
TEST_FILE  = os.path.join(SPLIT_DATA_DIR, "test.csv")

TRAIN_SCALED_FILE = os.path.join(SPLIT_DATA_DIR, "train_scaled.csv")
VAL_SCALED_FILE   = os.path.join(SPLIT_DATA_DIR, "val_scaled.csv")
TEST_SCALED_FILE  = os.path.join(SPLIT_DATA_DIR, "test_scaled.csv")
SCALER_PATH = os.path.join(LARGE_DATA_DIR, "05_feature_scaler.pkl")

# Load parquet files
X_train = pd.read_parquet(os.path.join(POST_SPLIT_DIR, "X_train.parquet")).values
y_train = pd.read_parquet(os.path.join(POST_SPLIT_DIR, "y_train.parquet")).values

X_val   = pd.read_parquet(os.path.join(POST_SPLIT_DIR, "X_val.parquet")).values
y_val   = pd.read_parquet(os.path.join(POST_SPLIT_DIR, "y_val.parquet")).values

X_test  = pd.read_parquet(os.path.join(POST_SPLIT_DIR, "X_test.parquet")).values
y_test  = pd.read_parquet(os.path.join(POST_SPLIT_DIR, "y_test.parquet")).values

# convert data to sequences for LSTM
def create_sequences(X, y, seq_len=16):
    """
    X: (num_samples, num_features)
    y: (num_samples, num_targets)
    seq_len: number of past timesteps for each input
    Returns:
        X_seq: (num_samples-seq_len, seq_len, num_features)
        y_seq: (num_samples-seq_len, num_targets)
    """
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_len):
        X_seq.append(X[i:i+seq_len])
        y_seq.append(y[i+seq_len])
    return np.array(X_seq), np.array(y_seq)

seq_len = 16  # e.g., use past 10 candles
X_train_seq, y_train_seq = create_sequences(X_train, y_train, seq_len)
X_val_seq, y_val_seq     = create_sequences(X_val, y_val, seq_len)
X_test_seq, y_test_seq   = create_sequences(X_test, y_test, seq_len)

print(X_train_seq.shape, y_train_seq.shape)

# convert to PyTorch tensors
batch_size = 64

train_dataset = TensorDataset(torch.tensor(X_train_seq, dtype=torch.float32),
                              torch.tensor(y_train_seq, dtype=torch.float32))
val_dataset = TensorDataset(torch.tensor(X_val_seq, dtype=torch.float32),
                            torch.tensor(y_val_seq, dtype=torch.float32))

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(val_dataset, batch_size=batch_size)

# define LSTM model
class CryptoLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers,
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x):
        # x: (batch, seq_len, input_dim)
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_dim).to(x.device)
        
        out, _ = self.lstm(x, (h0, c0))  # out: (batch, seq_len, hidden_dim)
        out = out[:, -1, :]  # take last timestep
        out = self.fc(out)
        return out
    
# train LSTM model
device = "cuda" if torch.cuda.is_available() else "cpu"

model = CryptoLSTM(input_dim=X_train_seq.shape[2],
                   hidden_dim=128,
                   output_dim=y_train_seq.shape[1],
                   num_layers=2).to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Load previous checkpoint if exists
start_epoch = 0
if os.path.exists(MODEL_PATH):
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"] + 1
    print(f"Resuming training from epoch {start_epoch}")

epochs = 100
best_val_loss = float('inf')
patience = 5
epochs_no_improve = 0
start_epoch = 0

for epoch in range(start_epoch, epochs):
    model.train()
    total_loss = 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    # validation
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            val_loss += criterion(pred, yb).item()
    
    avg_train_loss = total_loss / len(train_loader)
    avg_val_loss = val_loss / len(val_loader)
    print(f"Epoch {epoch+1}: TRAIN_LOSS={avg_train_loss:.4f}, VAL_LOSS={avg_val_loss:.4f}")
    
    # Early stopping
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        epochs_no_improve = 0
        # Save checkpoint
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": avg_val_loss
        }, MODEL_PATH)
        print("Saved new best model")
    else:
        epochs_no_improve += 1

    if epochs_no_improve >= patience:
        print("Early stopping triggered")
        break

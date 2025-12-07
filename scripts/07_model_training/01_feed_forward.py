import pandas as pd
import os 
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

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
MODEL_PATH = os.path.join(MODEL_DIR, "07_01_feed_forward.pt")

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

# ---------------------
# Define the MLP model
# ---------------------
class CryptoMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, output_dim)
        )

    def forward(self, x):
        return self.net(x)

batch_size = 64

# Convert numpy → tensors
X_train_tensor = torch.tensor(X_train, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train, dtype=torch.float32)
X_val_tensor   = torch.tensor(X_val, dtype=torch.float32)
y_val_tensor   = torch.tensor(y_val, dtype=torch.float32)

train_loader = DataLoader(TensorDataset(X_train_tensor, y_train_tensor), batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(TensorDataset(X_val_tensor, y_val_tensor), batch_size=batch_size)


# training loop
device = "cuda" if torch.cuda.is_available() else "cpu"

print(X_train.shape, y_train.shape)
model = CryptoMLP(input_dim=X_train.shape[1], output_dim=y_train.shape[1]).to(device)
criterion = nn.MSELoss()  # for regression; use BCEWithLogitsLoss() if classification
optimizer = optim.Adam(model.parameters(), lr=0.0005)

# Load previous checkpoint if exists
start_epoch = 0
if os.path.exists(MODEL_PATH):
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    start_epoch = checkpoint["epoch"] + 1
    print(f"Resuming training from epoch {start_epoch}")

# Early stopping parameters
patience = 5          # number of epochs to wait for improvement
min_delta = 1e-4      # minimum change to qualify as improvement
best_val_loss = float('inf')
epochs_no_improve = 0
epochs = 100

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
    
    # -------------------------
    # Early stopping check
    # -------------------------
    if avg_val_loss < best_val_loss - min_delta:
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
        print(f"Early stopping triggered after {epoch+1} epochs.")
        break


# prediction
model.eval()
X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
with torch.no_grad():
    y_pred = model(X_test_tensor).cpu().numpy()

print(y_pred.shape)  # (num_test_samples, num_targets)


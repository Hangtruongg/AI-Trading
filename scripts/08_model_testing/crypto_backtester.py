"""
crypto_backtester.py

A self-contained BacktestEngine class for row-by-row (walk-forward) backtesting of
feed-forward models (MLP) trained to predict multi-horizon log-returns.

Features:
- Chronological walk-forward inference (no lookahead)
- Per-target metrics (MAE, RMSE)
- Trading-signal simulation (long/short by sign)
- Plotting utilities
- Save/load results

Usage:
    from crypto_backtester import CryptoBacktester
    tester = CryptoBacktester(model, X_test, y_test, target_names=target_names, device=device)
    tester.run_backtest()
    tester.print_summary()
    tester.plot_target(0)
    tester.save_results("backtest_results.parquet")

"""

import os
import json
from typing import List, Optional, Dict, Any
import sys
import torch.nn as nn

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

class CryptoMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # Deeper network with layer norm, batch norm and dropout for multi-task learning
        self.input_norm = nn.LayerNorm(input_dim)
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(0.1),
            
            nn.Linear(128, output_dim)
        )

    def forward(self, x):
        # Normalize input features
        x = self.input_norm(x)
        return self.net(x)
    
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
CHECKPOINT_PATH = os.path.join(MODEL_DIR, "07_01_feed_forward_checkpoint.pt")
TENSORBOARD_DIR = os.path.join(BASE_DIR, "../../runs/feed_forward")

TRAIN_FILE = os.path.join(SPLIT_DATA_DIR, "train.csv")
VAL_FILE   = os.path.join(SPLIT_DATA_DIR, "val.csv")
TEST_FILE  = os.path.join(SPLIT_DATA_DIR, "test.csv")



X_test_path  = os.path.join(POST_SPLIT_DIR, "X_test.parquet")
y_test_path  = os.path.join(POST_SPLIT_DIR, "y_test.parquet")


class CryptoBacktester:
    def __init__(
        self,
        model: torch.nn.Module,
        X: np.ndarray,
        y: np.ndarray,
        target_names: List[str],
        device: str = "cpu",
        index: Optional[pd.DatetimeIndex] = None,
    ):
        """Initialize the backtester.

        Args:
            model: Trained PyTorch model (already moved to device or will be moved internally).
            X: Feature matrix (N x D) as numpy array in chronological order.
            y: Target matrix (N x M) as numpy array aligned to X.
            target_names: List of names for each target column (length M).
            device: 'cpu' or 'cuda'.
            index: Optional DatetimeIndex for the rows (helpful for plotting / saving).
        """
        assert len(target_names) == y.shape[1], "target_names length must match y shape[1]"

        self.model = model.to(device)
        self.device = device
        self.X = X
        self.y = y
        self.target_names = target_names
        self.index = index if index is not None else pd.RangeIndex(start=0, stop=len(X))

        # placeholders for results
        self.preds: Optional[np.ndarray] = None
        self.targets: Optional[np.ndarray] = None
        self.metrics: Optional[Dict[str, Any]] = None
        self.per_target_metrics: Optional[Dict[str, Dict[str, float]]] = None
        self.trading_stats: Optional[Dict[str, Dict[str, float]]] = None

    def run_backtest(self, batch_size: int = 1, verbose: bool = False) -> Dict[str, Any]:
        """Run chronological, row-by-row (or small-batch) inference to simulate deployment.

        Args:
            batch_size: process multiple rows at once to speed up, but keep chronological ordering.
            verbose: print progress every 10k rows.

        Returns:
            Dictionary containing preds, targets, mae, rmse.
        """
        self.model.eval()

        N = len(self.X)
        preds = []
        targets = []

        with torch.no_grad():
            i = 0
            while i < N:
                j = min(i + batch_size, N)
                x_batch = torch.tensor(self.X[i:j], dtype=torch.float32).to(self.device)
                out = self.model(x_batch).cpu().numpy()

                preds.append(out)
                targets.append(self.y[i:j])

                i = j
                if verbose and (i % 10000 == 0):
                    print(f"Processed {i}/{N}")

        self.preds = np.vstack(preds)
        self.targets = np.vstack(targets)

        # global metrics
        mae = float(np.mean(np.abs(self.preds - self.targets)))
        rmse = float(np.sqrt(np.mean((self.preds - self.targets) ** 2)))

        self.metrics = {"mae": mae, "rmse": rmse}

        # compute per-target metrics and trading stats
        self.per_target_metrics = self._compute_per_target_metrics()
        self.trading_stats = self._compute_trading_stats()

        return {
            "preds": self.preds,
            "targets": self.targets,
            "mae": mae,
            "rmse": rmse,
        }

    def _compute_per_target_metrics(self) -> Dict[str, Dict[str, float]]:
        out = {}
        for i, name in enumerate(self.target_names):
            p = self.preds[:, i]
            t = self.targets[:, i]
            mae = float(np.mean(np.abs(p - t)))
            rmse = float(np.sqrt(np.mean((p - t) ** 2)))
            out[name] = {"mae": mae, "rmse": rmse}
        return out

    def _compute_trading_stats(self) -> Dict[str, Dict[str, float]]:
        """Simple sign-based trading simulation: long if pred>0 else short.

        Returns per-target trading statistics.
        """
        stats = {}
        for i, name in enumerate(self.target_names):
            pred = self.preds[:, i]
            true = self.targets[:, i]

            signals = np.where(pred > 0, 1.0, -1.0)
            pnl = signals * true
            equity = pnl.cumsum()
            sharpe = np.mean(pnl) / (np.std(pnl) + 1e-8) * np.sqrt(252 * 24 * 4) #Annualized Sharpe for 15m bars

            total_return = float(pnl.sum())
            mean_pnl = float(pnl.mean())
            winrate = float((pnl > 0).mean())
            max_dd = float((np.maximum.accumulate(equity) - equity).max())
            peak = float(np.maximum.accumulate(equity).max())

            stats[name] = {
                "total_return": total_return,
                "mean_pnl": mean_pnl,
                "winrate": winrate,
                "max_drawdown": max_dd,
                "peak_equity": peak,
                "equity_curve": equity,
                "sharpe": float(sharpe)
            }
        return stats

    def print_summary(self):
        if self.metrics is None:
            print("No results yet. Call run_backtest() first.")
            return

        print("=== Backtest Summary ===")
        print(f"Global MAE: {self.metrics['mae']:.6f}")
        print(f"Global RMSE: {self.metrics['rmse']:.6f}\n")

        print("--- Per-target metrics ---")
        for k, v in self.per_target_metrics.items():
            print(f"{k}: MAE={v['mae']:.6f}, RMSE={v['rmse']:.6f}")

        print("\n--- Trading stats (sign strategy) ---")
        for k, v in self.trading_stats.items():
            print(f"{k}: total_return={v['total_return']:.6f}, winrate={v['winrate']:.3f}, max_dd={v['max_drawdown']:.6f}, sharpe={v['sharpe']:.3f}")

    def to_dataframe(self) -> pd.DataFrame:
        """Return a wide DataFrame with preds, targets and index if available."""
        if self.preds is None or self.targets is None:
            raise RuntimeError("No backtest results. Run run_backtest() first.")

        df = pd.DataFrame(index=self.index[: len(self.preds) ])

        # preds
        for i, name in enumerate(self.target_names):
            df[f"pred_{name}"] = self.preds[:, i]
            df[f"target_{name}"] = self.targets[:, i]

        return df

    def plot_target(self, idx: int = 0, figsize=(14, 4)):
        """Plot predictions vs targets for a single target index."""
        if self.preds is None:
            raise RuntimeError("No results to plot. Run run_backtest() first.")

        if idx < 0 or idx >= len(self.target_names):
            raise IndexError("target index out of range")

        name = self.target_names[idx]
        series = self.to_dataframe()

        plt.figure(figsize=figsize)
        plt.plot(series[f"target_{name}"].values, label="target")
        plt.plot(series[f"pred_{name}"].values, label="pred")
        plt.title(f"Backtest: {name}")
        plt.legend()
        plt.tight_layout()
        plt.show()

        plt.figure(figsize=figsize)
        plt.plot(self.trading_stats[name]['equity_curve'], label="Equity Curve")
        plt.title(f"Equity Curve: {name} | Sharpe: {self.trading_stats[name]['sharpe']:.3f}")
        plt.xlabel("Time Steps")
        plt.ylabel("Cumulative PnL")
        plt.legend()
        plt.tight_layout()
        plt.show()

    def save_results(self, path: str):
        """Save preds, targets, per-target metrics and trading stats to disk.

        - preds/targets saved as parquet
        - metrics saved as json
        """
        if self.preds is None:
            raise RuntimeError("No results to save. Run run_backtest() first.")

        df = self.to_dataframe()
        out_dir = os.path.dirname(path)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)

        # store dataframe
        df.to_parquet(path)

        # store metrics + stats
        meta = {
            "global_metrics": self.metrics,
            "per_target_metrics": self.per_target_metrics,
            "trading_stats": {},
            "target_names": self.target_names,
        }
        for k, v in self.trading_stats.items():
            # convert equity_curve to list
            stats_copy = {key: (v[key].tolist() if isinstance(v[key], np.ndarray) else v[key]) for key in v}
            meta["trading_stats"][k] = stats_copy
        meta_path = path + ".meta.json"
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)

        print(f"Saved results to {path} and {meta_path}")

import importlib.util

# ----------------------
# Example short CLI usage
# ----------------------
if __name__ == "__main__":
    # Minimal example showing how to run the backtester from a trained model
    try:
        # 1. Define the full path to the 'train.py' file
        train_module_path = 'c:/Users/VivoBook/OneDrive/Documents/GitHub/10-trading-Hangtruongg/scripts/07_model_training/train.py' # Use your full, calculated path

        # 2. Create the module spec and loader
        spec = importlib.util.spec_from_file_location("train_module", train_module_path)
        train = importlib.util.module_from_spec(spec)

        # 3. Execute the module code
        spec.loader.exec_module(train)

        # 4. Access the function
        load_model_checkpoint = train.load_model_checkpoint
    except Exception:
        load_model_checkpoint = None

    # --- Replace these with your actual objects ---
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    if X_test_path and y_test_path and os.path.exists(X_test_path) and os.path.exists(y_test_path):
        X_test = pd.read_parquet(X_test_path).to_numpy(dtype=np.float32)
        y_test = pd.read_parquet(y_test_path).to_numpy(dtype=np.float32)
    else:
        print("No X/Y paths provided. Exiting demo.")
        raise SystemExit(0)

    # load model if loader available
    if load_model_checkpoint is not None and os.path.exists(MODEL_PATH):
        # you must create the model architecture before calling load_model_checkpoint
        # Example: model = CryptoMLP(input_dim=X_test.shape[1], output_dim=y_test.shape[1])
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        print(checkpoint.keys())

        model = CryptoMLP(
            input_dim=X_test.shape[1],
            output_dim=y_test.shape[1],
            **checkpoint.get("model_config", {})
        )
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(DEVICE)
        model.eval()
    else:
        print("Model loader not found or model path missing. Exiting demo.")
        raise SystemExit(0)

    # target names must be provided in the correct order
    target_names = [f"T{i}" for i in range(y_test.shape[1])]

    backtester = CryptoBacktester(model=model, X=X_test, y=y_test, target_names=target_names, device=DEVICE)
    backtester.run_backtest(batch_size=256, verbose=True)
    backtester.print_summary()
    backtester.save_results("./backtest_results/backtest.parquet")

    # Plot first target
    backtester.plot_target(idx=0)
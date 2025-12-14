"""
- Pull last 5 trading days of 15-min bars from yfinance (to allow z-normalization),
then restrict decisions to the last 2 days of regular trading hours using Alpaca market calendar like in OHLCV_retriever.py
- Compute TA features with the same generate_features() used in processing
- Build 64-D embeddings using the trained MLP (best_*_model.pt)
"""

import os
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Tuple
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

import numpy
import pandas as pd
import yaml
import pytz
import requests
import importlib.util
import pickle
from alpaca.data.requests import CryptoBarsRequest
from alpaca.data.historical import CryptoHistoricalDataClient

import torch
from torch import nn

# Config
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "../../data")
LARGE_DATA_DIR = os.path.join(BASE_DIR, "../../data/large_data")
CONF_DIR = os.path.join(BASE_DIR, "../../conf")
MODEL_PATH = os.path.join(BASE_DIR, "../../models/07_01_feed_forward_checkpoint.pt")

SPLIT_DATA_DIR = os.path.join(BASE_DIR, "../../data/split_data")
IMAGE_DIR = os.path.join(BASE_DIR, "../../images/03_features_plotting")
IMAGE_DIR_ORG = os.path.join(BASE_DIR, "../../images")
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR_ORG, exist_ok=True)
DATASET_FILE = os.path.join(LARGE_DATA_DIR, "03_crypto_ml_dataset.parquet")
POST_SPLIT_DIR = os.path.join(BASE_DIR, "../../data/post_split_data")
os.makedirs(POST_SPLIT_DIR, exist_ok=True)

FEATURES_PY_PATH = os.path.join(BASE_DIR, "../../scripts/03_pre_split_prep/features.py")

# create feature_model (when module is not standard, need tto load from another file path)
spec = importlib.util.spec_from_file_location("features_model", FEATURES_PY_PATH)
features_module = importlib.util.module_from_spec(spec) if spec else None
if spec and spec.loader:
    spec.loader.exec_module(features_module) 
else:
    raise RuntimeError(f"Could not load features.py from {FEATURES_PY_PATH}")

generate_features = getattr(features_module, "compute_features")

# Load params and keys 
with open(os.path.join(CONF_DIR, "params.yaml"), "r") as f:
    params = yaml.safe_load(f)
with open(os.path.join(CONF_DIR, "keys.yaml"), "r") as f:
    keys = yaml.safe_load(f)

# Alpaca keys (Paper by default)
ALPACA_KEY_ID = keys["APCA_KEYS"]["APCA_API_KEY_ID"]
ALPACA_SECRET = keys["APCA_KEYS"]["APCA_API_SECRET_KEY"]

ALPACA_BASE = "https://paper-api.alpaca.markets"

client = CryptoHistoricalDataClient(api_key=ALPACA_KEY_ID, secret_key=ALPACA_SECRET)

# SYMBOL = "BTC/USDT"
USDT_PAIRS = ["BTC/USDT", "ETH/USDT", "LTC/USDT", "SOL/USDT"]
BTC_PAIRS = ["ETH/BTC", "LTC/BTC", "SOL/BTC"]
TIMEFRAMES = ["15m", "1h", "4h", "1d"]
PAIR_MAP = {
    "BTC/USDT": "BTCUSDT",
    "ETH/USDT": "ETHUSDT",
    "LTC/USDT": "LTCUSDT",
    "SOL/USDT": "SOLUSDT",

    "ETH/BTC": "ETHBTC",
    "LTC/BTC": "LTCBTC",
    "SOL/BTC": "SOLBTC",
}

LOOKBACK_BARS = 200
SLEEP_SECONDS = 60 * 15
TF_MAP = {
    "15m": TimeFrame(15, TimeFrameUnit.Minute),
    "1h": TimeFrame.Hour,
    "4h": TimeFrame(4, TimeFrameUnit.Hour),
    "1d": TimeFrame.Day,
}

MAX_POSITION_USD = 1000
ENTRY_THRESHOLD = 0.002
EXIT_THRESHOLD = 0.0005

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Model class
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
    
# Load model 
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

# debug to see model's key
state_dict = checkpoint["model_state_dict"]
for key in state_dict.keys():
    print(f"- {key}")

model = CryptoMLP(
    input_dim=checkpoint["model_state_dict"]["net.0.weight"].shape[1],
    output_dim=checkpoint["model_state_dict"]["net.12.weight"].shape[0],
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

EASTERN = pytz.timezone("US/Eastern")

# fetch data multi x multi
def fetch_multi_asset_bars(
    symbols: list[str],
    timeframes: dict[str, TimeFrame],
    lookback: int
) -> dict[tuple[str, str], pd.DataFrame]:
    
    out = {}
    
    for tf_str, tf_obj in timeframes.items():
        # Iterate through symbols individually for more robust fetching
        for sym in symbols:
            try:
                # 1. Request bars for ONE symbol at a time
                request = CryptoBarsRequest(
                    symbol_or_symbols=[sym],
                    timeframe=tf_obj,
                    limit=lookback
                )
                
                bars = client.get_crypto_bars(request).df
                
                if bars.empty:
                    print(f"Skipping {sym}/{tf_str}: No data returned.")
                    continue
                
                # 2. Extract, Clean Index, and Store
                # Since we requested only one symbol, the index should be a simple DatetimeIndex (Level 0)
                # and the symbol index (Level 1) can be cleanly dropped or doesn't exist.
                
                # Fix: Handle the possibility of a MultiIndex, but assume the simpler structure
                if bars.index.nlevels > 1:
                    df = bars.droplevel(level=1).copy() 
                else:
                    df = bars.copy()

                df.index = pd.to_datetime(df.index, utc=True).tz_convert(None)

                out[(sym, tf_str)] = df[
                    ["open", "high", "low", "close", "volume", "trade_count", "vwap"]
                ]
                
            except Exception as e:
                # Catch API errors for specific symbols
                print(f"Error fetching {sym} at {tf_str}: {e}")
                continue
                
    return out


# header
def alpaca_headers() -> Dict[str, str]:
    if not ALPACA_KEY_ID or not ALPACA_SECRET:
        raise RuntimeError("Alpaca API keys are missing!")
    return {
        "APCA-API-KEY-ID": ALPACA_KEY_ID,
        "APCA-API-SECRET-KEY": ALPACA_SECRET,
        "Content-Type": "application/json",
        "Accept": "application/json"
    }

def build_calendar_map(start_dt: datetime, end_dt: datetime) -> Dict[datetime.date, Tuple[datetime, datetime]]:
    # Alpaca calendar v2: /v2/calendar?start=YYYY-MM-DD&end=YYYY-MM-DD
    url = f"{ALPACA_BASE}/v2/calendar"
    params_q = {
        "start": start_dt.strftime("%Y-%m-%d"),
        "end": end_dt.strftime("%Y-%m-%d"),
    }
    r = requests.get(url, headers=alpaca_headers(), params=params_q, timeout=30)
    r.raise_for_status()
    days = r.json()
    cal_map: Dict[datetime.date, Tuple[datetime, datetime]] = {}
    for d in days:
        # d: {'date': '2025-09-24', 'open': '09:30', 'close': '16:00', ...}
        date_str = d.get("date")
        open_str = d.get("open")
        close_str = d.get("close")
        if not date_str or not open_str or not close_str:
            continue
        y, m, dd = map(int, date_str.split("-"))
        oh, om = map(int, open_str.split(":"))
        ch, cm = map(int, close_str.split(":"))
        open_dt = EASTERN.localize(datetime(y, m, dd, oh, om))
        close_dt = EASTERN.localize(datetime(y, m, dd, ch, cm))
        cal_map[open_dt.date()] = (open_dt, close_dt)
    return cal_map

def is_rth(ts: pd.Timestamp, cal_map: Dict[datetime.date, Tuple[datetime, datetime]]) -> bool:
    if ts.tzinfo is None:
        # Assume UTC if tz-naive
        ts_eastern = ts.tz_localize("UTC").astimezone(EASTERN)
    else:
        try:
            ts_eastern = ts.tz_convert(EASTERN)  # type: ignore[attr-defined]
        except Exception:
            ts_eastern = ts.tz_localize("UTC").astimezone(EASTERN)
    d = ts_eastern.date()
    if d not in cal_map:
        return False
    open_dt, close_dt = cal_map[d]
    return open_dt <= ts_eastern < close_dt


# position
def get_positions() -> List[dict]:
    url = f"{ALPACA_BASE}/v2/positions"
    r = requests.get(url, headers=alpaca_headers(), timeout=30)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    return r.json()

def has_position(symbol: str) -> bool:
    positions = get_positions()
    return any(p["symbol"] == symbol for p in positions)

def get_filled_orders_for_symbol(symbol: str, limit: int = 50) -> List[dict]:
    # /v2/orders?status=closed will include filled orders; we also filter by symbol client-side to be safe
    url = f"{ALPACA_BASE}/v2/orders"
    params_q = {
        "status": "closed",
        "limit": str(limit),
        "nested": "false",
        "direction": "desc",
    }
    r = requests.get(url, headers=alpaca_headers(), params=params_q, timeout=30)
    r.raise_for_status()
    orders = r.json()
    # Filter filled and by symbol
    out = []
    for o in orders:
        if str(o.get("status", "")).lower() != "filled":
            continue
        if str(o.get("symbol", "")).upper() != symbol.upper():
            continue
        out.append(o)
    return out
    
def submit_market_order(symbol: str, side: str, qty: int = 1) -> dict | None:
    url = f"{ALPACA_BASE}/v2/orders"
    payload = {
        "symbol": symbol,
        "qty": qty,
        "side": side.lower(),
        "type": "market",
        "time_in_force": "day",
    }
    try:
        r = requests.post(url, headers=alpaca_headers(), json=payload, timeout=30)
        r.raise_for_status()
        od = r.json()
        print(f"[order] {side.upper()} {qty} {symbol}: submitted id={od.get('id')}")
        return od
    except Exception as e:
        print(f"[order] {side.upper()} {symbol} failed: {e}")
        return None

def close_positions_older_than_30m():
    """Check open positions and sell those whose most recent BUY fill is >= 30 minutes ago."""
    try:
        positions = get_positions()
    except Exception as e:
        print(f"[pos] Cannot fetch positions: {e}")
        return

    if not positions:
        print("[pos] No open positions.")
        return

    now_utc = datetime.now(timezone.utc)
    cutoff = now_utc - timedelta(minutes=30)

    for p in positions:
        symbol = p.get("symbol") or p.get("asset_symbol")
        if not symbol:
            continue
        try:
            qty_str = p.get("qty") or p.get("quantity")
            qty = int(float(qty_str)) if qty_str is not None else None
        except Exception:
            qty = None
        if not qty:
            continue

        # Find last filled BUY order for this symbol
        try:
            orders = get_filled_orders_for_symbol(symbol, limit=50)
        except Exception as e:
            print(f"[pos] get_orders failed for {symbol}: {e}")
            continue

        last_buy_fill = None
        for o in orders:
            side = str(o.get("side", "")).lower()
            if side != "buy":
                continue
            filled_at = o.get("filled_at")
            if not filled_at:
                continue
            try:
                # ISO8601 with Z
                dt = datetime.fromisoformat(str(filled_at).replace("Z", "+00:00"))
            except Exception:
                continue
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            else:
                dt = dt.astimezone(timezone.utc)
            if (last_buy_fill is None) or (dt > last_buy_fill):
                last_buy_fill = dt

        if last_buy_fill and last_buy_fill <= cutoff:
            print(f"[pos] Closing {symbol}: last BUY fill at {last_buy_fill.isoformat()} (<= {cutoff.isoformat()})")
            submit_market_order(symbol, side="sell", qty=qty)
        else:
            print(f"[pos] Keep {symbol}: last BUY fill at {last_buy_fill}")

def generate_multi_asset_multi_tf_features(
    bars: dict[tuple[str, str], pd.DataFrame],
    base_timeframe: str = "15m"
) -> pd.DataFrame:
    feature_blocks = []

    # Base index (15m)
    base_index = None

    for (symbol, tf), df in bars.items():
        pair_name = PAIR_MAP[symbol]

        f = generate_features(df, pair_name, tf)

        # Establish base index
        if tf == base_timeframe and base_index is None:
            base_index = f.index

        # Align higher TF to 15m
        if tf != base_timeframe:
            f = (
                f
                .reindex(base_index, method="ffill")
                .loc[base_index]
            )

        # Prefix columns
        # f = f.add_prefix(f"{pair_name}__{tf}__")

        feature_blocks.append(f)

    # Combine all
    X = pd.concat(feature_blocks, axis=1)

    # Final cleanup
    X = X.dropna()

    return X


# =========================
# MAIN LOOP
# =========================

print("LIVE PAPER TRADING STARTED")

while True:
    try:
        # Build calendar map the last ~ 10 days
        end_dt = datetime.now(tz=EASTERN)
        start_dt = end_dt - timedelta(days=10)
        cal_map = build_calendar_map(start_dt=start_dt, end_dt=end_dt)

        # Download 5 days of 15mins datas
        print(f"\n[{datetime.utcnow()}] Fetching data...")
        symbols = USDT_PAIRS + BTC_PAIRS
        print("PAIR_MAP keys:", PAIR_MAP.keys())
        bars = fetch_multi_asset_bars(
            symbols=symbols,
            timeframes=TF_MAP,
            lookback=LOOKBACK_BARS
        )

        print("bars size:", len(bars))
        print("bars keys sample:", list(bars.keys())[:5])

        X_all = generate_multi_asset_multi_tf_features(
            bars,
            base_timeframe="15m"
        )

        # Enforce training feature order
        X_all = X_all[feature_columns]

        X_live = X_all.iloc[-1].values.reshape(1, -1)

        with torch.no_grad():
            pred = model(torch.tensor(X_live, dtype=torch.float32).to(DEVICE))

        pred_4h = pred[0]  # adjust index if needed
        price = df["close"].iloc[-1]
        position = get_positions()

        print(f"Prediction 4h: {pred_4h:.5f}, Position: {position}")

        qty = MAX_POSITION_USD / price

        # ENTRY
        if pred_4h > ENTRY_THRESHOLD and position == 0:
            print("LONG ENTRY")
            submit_market_order("buy", qty)

        # EXIT
        elif pred_4h < EXIT_THRESHOLD and position > 0:
            print("EXIT POSITION")
            submit_market_order("sell", position)

    except Exception as e:
        print("ERROR:", e)
        break

    close_positions_older_than_30m()
    
    time.sleep(SLEEP_SECONDS)


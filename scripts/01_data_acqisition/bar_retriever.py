import os
import yaml
import pandas as pd
import yfinance as yf
from pandas_market_calendars import get_calendar


# Load YAML configuration
def load_config(config_path="config.yaml"):
    """Loads configuration settings from a YAML file."""
    try:
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Error: Config file not found at {config_path}")
        exit()


# Load ticker symbols from CSV
def load_tickers(csv_path="tickers.csv"):
    """Loads a list of ticker symbols from a CSV file."""
    try:
        df = pd.read_csv(csv_path)
        return df["symbol"].tolist()
    except FileNotFoundError:
        print(f"Error: Tickers file not found at {csv_path}")
        exit()


# fetch yahoo daily bars 
def fetch_yahoo_bars(symbol, start, end, interval="1d"):
    """Fetches historical bars (e.g., 1d, 1wk) using yfinance."""
    print(f"Fetching {interval} bars for {symbol} from {start} to {end}")
    
    df = yf.download(
        tickers=symbol,
        interval=interval,
        start=start,
        end=end,
        progress=False
    )
    return df


# convert yahoo dataframe (remains the same)
def convert_to_bar_table(df):
    """Renames columns and adds calculated fields to mimic Alpaca StockBars format."""
    df = df.rename(columns={
        "Open": "open",
        "High": "high",
        "Low": "low",
        "Close": "close",
        "Volume": "volume",
    })

    # Add fields to mimic Alpaca StockBars format
    # Using simple average for VWAP as true VWAP requires trade-level data
    df["vwap"] = (df["high"] + df["low"] + df["close"]) / 3
    df["trade_count"] = None 

    df.index.name = "timestamp"
    # Ensure the timestamp index is tz-naive for compatibility if fetching daily data
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
        
    return df[["open", "high", "low", "close", "volume", "trade_count", "vwap"]]


# save dataframe as parquet
def save_as_parquet(df, symbol, output_path):
    """Creates directory and saves DataFrame to a Parquet file."""
    os.makedirs(output_path, exist_ok=True)
    symbol_clean = symbol.replace("=", "_")
    filepath = os.path.join(output_path, f"{symbol_clean}.parquet")
    df.to_parquet(filepath)
    print(f"Saved parquet → {filepath}")


# main pipline (updated for daily data)
def main():
    """Main execution pipeline for fetching and saving daily historical data."""

    # Load config
    config = load_config()

    START_DATE = config["data_source"]["start_date"]
    END_DATE = config["data_source"]["end_date"]
    INTERVAL = config["data_source"]["interval"] # Should be set to "1d" in config.yaml
    OUT_PATH = config["storage"]["output_path"]

    # Load tickers
    tickers = load_tickers()

    counter = 1
    for symbol in tickers:
        print(f"\n--- Processing {counter}/{len(tickers)}: {symbol} ---")
        counter += 1

        # Download raw Yahoo bars (using '1d' or config interval)
        df_raw = fetch_yahoo_bars(symbol, START_DATE, END_DATE, INTERVAL)
        
        if df_raw is None or df_raw.empty:
            print(f"No data returned for {symbol}")
            continue

        # Market-hour filtering (SKIPPED/REMOVED for daily data)
        # We use df_raw directly, as daily bars are inherently market-filtered
        df_filtered = df_raw

        # Convert to Alpaca-style bar structure
        df_bars = convert_to_bar_table(df_filtered)

        #  Save as parquet
        save_as_parquet(df_bars, symbol, OUT_PATH)


if __name__ == "__main__":
    main()
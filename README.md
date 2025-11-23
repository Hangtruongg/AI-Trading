# Trading Futures

### Problem Definition
**Concide Description of the problem**

We want to build a machine learning model that predicts whether the price of the S&P 500 E-mini futures (ES=F) will go up or down over future time intervals

This is a binary classification problem based on historical market data

The core idea: Given recent price movements, trend indicators (like EMAs), and volume behavior, the model estimates the direction of the next trend window

**Target**
We predict the trend direction over multiple future horizons
t = [5, 10, 15, 20, 30, 60, 120, 240, 360, 480, 720, 960, 1200] minutes

For each minute and each window lenght `t`, we compute:
- the linear regression slope of preices across the nest t minutes
- normalized by the mean price of that window

Then we probably convert it to a binary label

`1` -> price increases over the next t minutes

`0` -> price decreases or stays flat

**Input Features**
- Raw market data (OHLCV): Open price, high price, low price, close price, volume
- Normalized VWAP (volume weighted average price) and volume
- Normalized Exponential Moving Averages (EMA) for the same time horizons t=[5, 10, 15, 20, 30, 60, 120, 240, 360, 480, 720, 960, 1200] minutes
- Slope and second order slope of EMAs

### Procedure Overview 
- Collects for all S&P 500 tickers minute bars from 2020-01-01 → 2025-06-25.
- Engineers above features for each symbol for each minute.
- Predicts direction of trend over next 30 minutes (entry-network) using feed-forward neural network ([128, 64] hidden layers, dropout 0.1, ReLU activation).
- Use decision tree (depth=10) with embeddings (hidden layer with 64 neurons) to predict entry points with positive trend direction.
- Implement trading strategy in Alpaca, that enters positions at predicted entry points and holds them for 30 minutes.

**We hope to find patterns of EMA crossovers and volume spikes that precede upward trends in future prices.**

## Data Acquisition
**Approach to Acquire Raw Data**

We acquire historical S&P 500 E-mini futures data using the Yahoo Finance API (via yfinance)
1. Future market: Yahoo Finance Futures
2. Requet historical candlestick (kline) data over t=[5, 10, 15, 20, 30, 60, 120, 240, 360, 480, 720, 960, 1200]
3. Store raw data in local file (CSV/JSON) for later preprocessing
4. Inspect samples to confirm data quality

**APIs Used**

`Yahoo Finance` (via yfinance library), works for S&P 500 E-mini, Crude oil, Gold

**Script**

[scripts/01_data_acquisition/bar_retriever.py](./scripts/01_data_acqisition/bar_retriever.py)

Pulls **1-day** adjusted bars (adjusts for plits and dividends) from **2020-01-01 -> 2025-06-25** and writes `symbol.parquet` files to `scripts\01_data_acqisition\data\bars\ES_F.parquet`

Bar data example: 

<img src="./scripts/01_data_acqisition/images/01_bar_data_json_example.png" alt="drawing" width="800"/>


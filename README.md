# Trading Crypto

### Problem Definition
**Concide Description of the problem**

We aim to build a machine learning model that predicts the long-term trend of cryptocurrency prices based on historical market data.


**Target**

The model will predict the price movement direction over multiple time horizons:

- [15, 30, 60] mins
- [4. 8, 12, 16, 20] hours
- 1 day

**Input Features**
- Raw market data (OHLCV): Open price, high price, low price, close price
- Technical indicators: Volume, VWAP, Trade Count, EMA, MACD, RSI, ATR, Boilinger Bands, OBV, log return (past)
- Sentiment data: from news articles, Twitter, and other social media sources (not implemented yet)

## Step 1: Data Acquisition
**Approach to Acquire Raw Data**

We will obtain historical cryptocurrency data via the Alpaca API:

1. Targeting the crypto market, including major coins such as BTC, ETH, and selected altcoins

2. Requesting historical OHLCV data over different intervals

3. Storing the raw data locally in CSV files for preprocessing and feature engineering

**APIs Used**

- Alpaca

**Script**

[scripts/01_data_acquisition/OHLCV_retriever.py](./scripts/01_data_acquisition/OHLCV_retriever.py)

Pulls data from **2020-01-01 -> 2025-09-12** and writes `.csv` files to folder `data/large_data`

Data example: 
[data/large_data/01_USDTpairs_OHLCV_15Mins.csv](./data/large_data/01_USDTpairs_OHLCV_15Mins.csv)

## Step 2: Data Understanding (old version need to update)
**Correlation heatmap for log returns of several cryptocurrencies**

![02_correlation_heatmap](./images/02_heatmaps_3x3_grid.png)

Focus on the pairs with the highest absolite values (strongest positive correlation) on correlation heatmap

- BTC and ETH are the two largest cryptocurrencies and have strong positive correlation (r>0.8)

- BTC/USTD shows a strong buy signal, expected that another highly correlated pair like ETH/USTD or SOL/USTD to follow

--> Cross-Asset Feature Generation

## Step 3: Data Preparation (Pre-Split)

**Primary Focus**
- Target: BTC/USDT, ETH/USDT, LTC/USDT, SOL/USDT
- TIMEFRAMES = 15m

**Secondary Focus**
- BTCpairs: ETH/BTC, LTC/BTC, SOL/BTC
- TIMEFRAMES = ["15m", "1h", "4h", "1d"]

**Technical indicators**
- EMA (Exponential MA): captures recent trend more heavily (20,50)
- RSI (Relative Strength Index): dectects overbought/oversold (14)
- Bollinger Bands: (20,2): Volatility & breakout signals
- ATR (Average True Range) : (14): Measures volatility
- VWAP: weigted average price fpr institional bias
- Volume
- Trade Count
- MACD
- OBV
- Log Return
- Extra: SMA (if consider bull and bear market)

**Extra Features**
- sentiment from news, twitter, reddit: could be sentiment polarity scores per timestamp (not implemented yet)

**Process**
- Load raw OHLCV data
- Compute raw features for all pairs 
- Compute technical indicators for all pairs using libraries `ta`
- Align all features and target to the same timestamp (15min)
- Drop NaN rows after indicator computation

**Plots** (old version need to update)
![03_features_technical_indicators](./images/03_features_technical_3x3_grid.png)

**Feature Selection**
- Reflect trend: EMA9, EMA21, EMA50
- Reflect momentum: RSI14, MACD, MACD_signal
- Reflect volatility: ATR14, Bollinger Bands(high/low)
- OBV
- Log_return (past)

**Target**
- Log_return (future)
- Target coins: ["BTCUSDT", "ETHUSDT", "LTCUSDT", "SOLUSDT"]

## Step 4: Split Data

- Rolling window 200 (approximatly 50 hours)
- Normalize data using Z-Score

**Script:**
[scripts/04_split_data/split_dataset.py](./scripts/04_split_data/split_dataset.py)

## Step 5: Post-Split

- Split into X and y data for train/val/test
- Drop missing value

## Step 7: Model Training

### (1). Feed Forward

**Step:**
- Loads experiment config and the engineered feature list
- Builds a simple MLP regressor with:
  - ReLU activations
  - Adam optimizer
  - Learning rate: 0.005
  - Batch size: 64
  - Criterion: MSEloss
- Implenment early stopping
- Saves best checkpoints for lowest validation loss

**Script**
[scripts/07_model_training/01_feed_forward.py](./scripts/07_model_training/01_feed_forward.py)

**Plots**

**Models:**
[07_01_feed_forward.pt](./models/07_01_feed_forward.pt)

### (2). LSTM

**Step:**
- Create sequence with sequence length = 16
- Batch size: 64
- min_delta = 1e-4  
- implement early stopping 


**Script**
[scripts/07_model_training/02_LSTM.py](./scripts/07_model_training/02_LSTM.py)

**Plots**

**Models:**
[07_02_LSTM.pt](./models/07_02_LSTM.pt)
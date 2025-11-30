# Trading Crypto

### Problem Definition
**Concide Description of the problem**

We aim to build a machine learning model that predicts the short- and long-term trend of cryptocurrency prices based on historical market data.


**Target**
The model will predict the price movement direction over multiple time horizons:

- Short-term: 5 minutes and 15 minutes

- Long-term: 1 day

**Input Features**
- Raw market data (OHLCV): Open price, high price, low price, close price, volume, vwap
- Technical indicators: e.g., EMA, RSI, MACD, Bollinger Bands
- Sentiment data: from news articles, Twitter, and other social media sources

## Data Acquisition
**Approach to Acquire Raw Data**

We will obtain historical cryptocurrency data via the Alpaca API:

1. Targeting the crypto market, including major coins such as BTC, ETH, and selected altcoins

2. Requesting historical OHLCV data over different intervals: 5-minute, 15-minute, and daily bars

3. Storing the raw data locally in CSV files for preprocessing and feature engineering

**APIs Used**

- Alpaca

**Script**

[scripts/01_data_acquisition/OHLCV_retriever.py](./scripts/01_data_acqisition/OHLCV_retriever.py)

Pulls **1-day** adjusted bars (adjusts for plits and dividends) from **2020-01-01 -> 2025-06-25** and writes `.csv` files to folder `data`

Bar data example: 

[bar_data_example](./data/01_BTCPairs_Alpaca_OHLCV_1Day_data.csv)

## Data Understanding
**Correlation heatmap for log returns of several cryptocurrencies**

![02_correlation_heatmap](./images/02_heatmaps_3x3_grid.png)

Focus on the pairs with the highest absolite values (strongest positive correlation) on correlation heatmap

- BTC and ETH are the two largest cryptocurrencies and have strong positive correlation (r>0.8)

- BTC/USTD shows a strong buy signal, expected that another highly correlated pair like ETH/USTD or SOL/USTD to follow

--> Cross-Asset Feature Generation

## Data Preparation (Pre-Split)

**Primary Focus**
- Target: BTC/USDT
- Features can be generated: Lagged Return, Cross-Asset Spread, Cross-Asset RSI, Cross-Asset MACD
(momentum, volatility and order flow)

**Secondary Focus**
- consider to use the pair with the weakest correlation like BNB/DAI or LTC/DAI or USDC/DAI to measure market decoupling

**Technical indicators**
- EMA (Exponential MA): captures recent trend more heavily (20,50)
- RSI (Relative Strength Index): dectects overbought/oversold (14)
- Bollinger Bands: (20,2): Volatility & breakout signals
- ATR (Average True Range) : (14): Measures volatility
- VWAP: weigted average price fpr institional bias
- Extra: SMA, MACD

**Extra Features**
- Cross-asset features: BTC dominance, ETH/BTC returns vs BTC/USDT returns, correlations or ratios of altcoins to BTC
- sentiment from news, twitter, reddit: could be sentiment polarity scores per timestamp

**Targets**
- Price movement direction (classification):
    + Binary: Up(1)/Down(0)
    + Horizons: 5m, 15m, 1-day
- Price return (regression)
    + target = log return over next horizon

**Process**
- Load raw OHLCV data
- Compute returns for symbol BTC/USDT
- Compute technical indicators for BTC/USDT using libraries `ta`
- Align all features and target to the same timestamp
- Normalize/scale features (if needed)
- Drop NaN rows after indicator computation

**Plots**
![03_features_technical_indicators](./images/03_features_technical_3x3_grid.png)

**Feature Selection**
- Reflect trend: EMA20, EMA50
- Reflect momentum: RSI, MACD
- Reflect volatility: ATR, Bollinger Bands
- Optional: cross-asset returns


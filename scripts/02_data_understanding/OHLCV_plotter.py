import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import glob
import os

# config
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "../../data")
LARGE_DATA_DIR = os.path.join(BASE_DIR, "../../data/large_data")
IMAGE_DIR = os.path.join(BASE_DIR, "../../images/02_heatmap_correlation")
IMAGE_DIR_ORG = os.path.join(BASE_DIR, "../../images")
os.makedirs(IMAGE_DIR, exist_ok=True)
os.makedirs(IMAGE_DIR_ORG, exist_ok=True)

# save images
heatmap_btc_1day = os.path.join(IMAGE_DIR, "02_BTCpairs_1Day_Correlation_Heatmap.png")
heatmap_btc_5mins = os.path.join(IMAGE_DIR, "02_BTCpairs_5Mins_Correlation_Heatmap.png")
heatmap_btc_15mins = os.path.join(IMAGE_DIR, "02_BTCpairs_15Mins_Correlation_Heatmap.png")
heatmap_usdt_1day = os.path.join(IMAGE_DIR, "02_USDTpairs_1Day_Correlation_Heatmap.png")
heatmap_usdt_5mins = os.path.join(IMAGE_DIR, "02_USDTpairs_5Mins_Correlation_Heatmap.png")
heatmap_usdt_15mins = os.path.join(IMAGE_DIR, "02_USDTpairs_15Mins_Correlation_Heatmap.png")
linechart_btc_1day = os.path.join(IMAGE_DIR_ORG, "02_BTCpairs_1Day_Price_Trend_Linechart.png")

# path to csv files
csv_BTCpairs_1day = os.path.join(DATA_DIR, "01_BTCPairs_Alpaca_OHLCV_1Day_data.csv")
csv_BTCpairs_5mins = os.path.join(LARGE_DATA_DIR, "01_BTCPairs_Alpaca_OHLCV_5Mins_data.csv")
csv_BTCpairs_15mins = os.path.join(LARGE_DATA_DIR, "01_BTCPairs_Alpaca_OHLCV_15Mins_data.csv")

csv_USDTpairs_1day = os.path.join(DATA_DIR, "01_USDTPairs_Alpaca_OHLCV_1Day_data.csv")
csv_USDTpairs_5mins = os.path.join(LARGE_DATA_DIR, "01_USDTPairs_Alpaca_OHLCV_5Mins_data.csv")
csv_USDTpairs_15mins = os.path.join(LARGE_DATA_DIR, "01_USDTPairs_Alpaca_OHLCV_15Mins_data.csv")

# choose timeframe to analyze
selected_file = csv_USDTpairs_1day # change to another timeframe if needed

# load csv
df = pd.read_csv(selected_file)

# ensure timestamp is datetime
df['timestamp'] = pd.to_datetime(df['timestamp'])

# pivot to wide format for easier plotting
# eg: from timestamp | symbol | close -> timestamp | BTC/USDT | ETH/USDT....
df_close = df.pivot_table(index='timestamp', columns='symbol', values='close')

df_close = df_close.sort_index()

# remove symbols for missing data
df_close = df_close.dropna(axis=0, how='any')

# log returns
returns = np.log(df_close / df_close.shift(1)).dropna()

# correlation matrix
corr_matrix = returns.corr()

# plot heatmap
plt.figure(figsize=(14, 10))
sns.heatmap(corr_matrix,cmap='coolwarm', annot=True, fmt=".2f", linewidths=0.5)
plt.title('Cryptocurrency 15 Mins Log Returns Correlation Matrix', fontsize=16)
plt.tight_layout()
plt.savefig(heatmap_usdt_15mins)
plt.show()

# plot line charts of closing prices eg: BTC/USTD 1 day timeframe
plt.figure(figsize=(14, 7))

plt.plot(df_close.index, df_close["BTC/USDT"], label="BTC/USDT")

plt.title("Price Trend Over Time (BTC/USTD 1 Day)", fontsize=16)
plt.xlabel("Time")
plt.ylabel("Close Price")
plt.legend()
plt.tight_layout()
plt.savefig(linechart_btc_1day)
plt.show()


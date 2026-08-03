import yfinance as yf
import pandas as pd

tickers = ['AAPL','MSFT','GOOGL','AMZN','JPM','JNJ','PG','XOM','V','NVDA']
benchmark = 'SPY'
all_tickers = tickers + [benchmark]

data = yf.download(all_tickers, start='2022-01-01', end='2026-07-31')['Close']
data.to_csv('raw_prices.csv')

print(data.head())
print(data.shape)
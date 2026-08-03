import pandas as pd

# Load what we saved in step 2
prices = pd.read_csv('raw_prices.csv', index_col=0, parse_dates=True)

tickers = ['AAPL','MSFT','GOOGL','AMZN','JPM','JNJ','PG','XOM','V','NVDA']
benchmark = 'SPY'

daily_returns = prices.pct_change().dropna()

# 2. Portfolio return = weighted average of holding returns (equal weight = 10% each)
weights = {t: 1/len(tickers) for t in tickers}
daily_returns['portfolio_return'] = sum(daily_returns[t] * w for t, w in weights.items())

# 3. Rename benchmark column for clarity
daily_returns.rename(columns={benchmark: 'benchmark_return'}, inplace=True)

# 4. Cumulative return series (for the performance chart later)
cum_returns = (1 + daily_returns[['portfolio_return', 'benchmark_return']]).cumprod() - 1

# Save both — you'll need daily_returns for risk calcs, cum_returns for charting
daily_returns.to_csv('daily_returns.csv')
cum_returns.to_csv('cumulative_returns.csv')

print(daily_returns[['portfolio_return','benchmark_return']].tail())
print("\nCumulative return so far:")
print(cum_returns.tail(1))
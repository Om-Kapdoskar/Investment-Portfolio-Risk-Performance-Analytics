import pandas as pd
import numpy as np
import sqlite3
from datetime import datetime

conn = sqlite3.connect('portfolio_analytics.db')

def log_run(step_name, status, rows_affected=0, error_message=None):
    log_df = pd.DataFrame([{
        'run_timestamp': datetime.now().isoformat(),
        'step_name': step_name,
        'status': status,
        'rows_affected': rows_affected,
        'error_message': error_message
    }])
    log_df.to_sql('pipeline_log', conn, if_exists='append', index=False)

try:
    prices = pd.read_sql("SELECT * FROM fact_prices ORDER BY date", conn, parse_dates=['date'])
    prices_wide = prices.pivot(index='date', columns='ticker', values='close')

    daily_returns = prices_wide.pct_change().dropna()

    periods = 252
    weights = {t: 1/10 for t in ['AAPL','MSFT','GOOGL','AMZN','JPM','JNJ','PG','XOM','V','NVDA']}

    results = []
    for ticker in weights.keys():
        r = daily_returns[ticker]
        annual_return = r.mean() * periods
        annual_vol = r.std() * np.sqrt(periods)
        results.append({
            'ticker': ticker,
            'annualized_return': annual_return,
            'annualized_volatility': annual_vol,
            'weight': weights[ticker]
        })

    holding_df = pd.DataFrame(results)
    holding_df.to_sql('mart_holding_risk_return', conn, if_exists='replace', index=False)

    log_run('calc_holding_risk_return', 'success', len(holding_df))
    print(holding_df)

except Exception as e:
    log_run('calc_holding_risk_return', 'failed', 0, str(e))
    print(f"Error: {e}")

conn.close()
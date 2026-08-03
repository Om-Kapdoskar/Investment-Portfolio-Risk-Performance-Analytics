# load_to_db.py
import pandas as pd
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
    # Load prices (reshape from wide to long format — proper fact table style)
    prices = pd.read_csv('raw_prices.csv', index_col=0, parse_dates=True)
    prices_long = prices.reset_index().melt(id_vars=prices.reset_index().columns[0], var_name='ticker', value_name='close')
    prices_long.columns = ['date', 'ticker', 'close']
    prices_long['date'] = prices_long['date'].astype(str)
    prices_long['date'] = prices_long['date'].astype(str)
    prices_long.to_sql('fact_prices', conn, if_exists='replace', index=False)
    log_run('load_fact_prices', 'success', len(prices_long))

    # Load daily returns
    returns = pd.read_csv('daily_returns.csv', index_col=0, parse_dates=True)
    returns_to_load = returns[['portfolio_return', 'benchmark_return']].reset_index()
    returns_to_load.columns = ['date', 'portfolio_return', 'benchmark_return']  # force names regardless of original index name
    returns_to_load['date'] = returns_to_load['date'].astype(str)
    returns_to_load['date'] = returns_to_load['date'].astype(str)
    returns_to_load.to_sql('fact_daily_returns', conn, if_exists='replace', index=False)
    log_run('load_fact_daily_returns', 'success', len(returns_to_load))

    print("Load complete.")

except Exception as e:
    log_run('load_pipeline', 'failed', 0, str(e))
    print(f"Error: {e}")

conn.close()
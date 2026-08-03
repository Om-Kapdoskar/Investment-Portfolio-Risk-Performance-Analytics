import pandas as pd
import numpy as np
import statsmodels.api as sm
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
    # Load portfolio returns from SQL
    returns = pd.read_sql("SELECT * FROM fact_daily_returns ORDER BY date", conn, parse_dates=['date'])
    returns.set_index('date', inplace=True)

    # Load factor data
    factors = pd.read_csv('factor_data.csv', parse_dates=['date'])
    factors.set_index('date', inplace=True)

    # Merge — inner join keeps only dates where BOTH datasets have data
    merged = returns.join(factors, how='inner')
    merged['portfolio_excess'] = merged['portfolio_return'] - merged['rf']

    window = 126
    results = []

    for i in range(window, len(merged)):
        window_data = merged.iloc[i-window:i]
        date = merged.index[i]

        X = sm.add_constant(window_data[['mkt_rf', 'smb', 'hml']])
        y = window_data['portfolio_excess']
        model = sm.OLS(y, X).fit()

        results.append({
            'date': date.strftime('%Y-%m-%d'),
            'alpha_daily': model.params['const'],
            'beta_mkt': model.params['mkt_rf'],
            'beta_smb': model.params['smb'],
            'beta_hml': model.params['hml'],
            'r_squared': model.rsquared
        })

    factor_df = pd.DataFrame(results)
    factor_df.to_sql('mart_factor_exposure', conn, if_exists='replace', index=False)

    log_run('calc_factor_exposure', 'success', len(factor_df))
    print(f"Calculated factor exposure for {len(factor_df)} rolling windows.")
    print(factor_df.tail())

except Exception as e:
    log_run('calc_factor_exposure', 'failed', 0, str(e))
    print(f"Error: {e}")

conn.close()
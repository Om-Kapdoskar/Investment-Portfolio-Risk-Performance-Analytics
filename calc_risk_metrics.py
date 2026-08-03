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
    # Pull returns from SQL (not CSV — this is the pipeline talking to itself properly)
    returns = pd.read_sql("SELECT * FROM fact_daily_returns ORDER BY date", conn, parse_dates=['date'])
    returns.set_index('date', inplace=True)

    risk_free_annual = 0.03  # approx — we'll pull real T-bill rate from FRED later
    risk_free_daily = risk_free_annual / 252
    periods = 252

    def sharpe_ratio(r):
        excess = r - risk_free_daily
        return (excess.mean() / excess.std()) * np.sqrt(periods)

    def sortino_ratio(r):
        excess = r - risk_free_daily
        downside = excess[excess < 0]
        downside_std = downside.std()
        return (excess.mean() / downside_std) * np.sqrt(periods)

    def historical_var(r, confidence):
        return r.quantile(1 - confidence)

    def max_drawdown(r):
        cum = (1 + r).cumprod()
        rolling_max = cum.cummax()
        drawdown = (cum - rolling_max) / rolling_max
        return drawdown.min()

    # Calculate on ROLLING 6-month (126 trading day) windows — this is what makes it a time series
    # instead of one static number, and it's what your dashboard trend charts need
    window = 126
    results = []

    for i in range(window, len(returns)):
        window_data = returns['portfolio_return'].iloc[i-window:i]
        date = returns.index[i]

        results.append({
            'date': date.strftime('%Y-%m-%d'),
            'sharpe_ratio': sharpe_ratio(window_data),
            'sortino_ratio': sortino_ratio(window_data),
            'var_95': historical_var(window_data, 0.95),
            'var_99': historical_var(window_data, 0.99),
            'max_drawdown': max_drawdown(window_data),
            'volatility_annualized': window_data.std() * np.sqrt(periods)
        })

    metrics_df = pd.DataFrame(results)
    metrics_df.to_sql('mart_risk_metrics', conn, if_exists='replace', index=False)

    log_run('calc_risk_metrics', 'success', len(metrics_df))
    print(f"Calculated risk metrics for {len(metrics_df)} rolling windows.")
    print(metrics_df.tail())

except Exception as e:
    log_run('calc_risk_metrics', 'failed', 0, str(e))
    print(f"Error: {e}")

conn.close()

print(metrics_df[['var_95','var_99','max_drawdown']].nunique())
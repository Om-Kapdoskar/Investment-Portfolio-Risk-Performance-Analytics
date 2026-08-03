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
    returns = pd.read_sql("SELECT * FROM fact_daily_returns ORDER BY date", conn, parse_dates=['date'])
    returns.set_index('date', inplace=True)

    risk_free_annual = 0.03
    risk_free_daily = risk_free_annual / 252
    periods = 252
    window = 126

    results = []

    for i in range(window, len(returns)):
        port = returns['portfolio_return'].iloc[i-window:i]
        bench = returns['benchmark_return'].iloc[i-window:i]
        date = returns.index[i]

        # Beta: covariance(portfolio, benchmark) / variance(benchmark)
        covariance = np.cov(port, bench)[0][1]
        benchmark_variance = np.var(bench)
        beta = covariance / benchmark_variance

        # Annualized returns over the window
        port_annual_return = port.mean() * periods
        bench_annual_return = bench.mean() * periods

        # Alpha (CAPM-based): actual return minus what CAPM predicts given beta
        expected_return = risk_free_annual + beta * (bench_annual_return - risk_free_annual)
        alpha = port_annual_return - expected_return

        # Tracking error: std dev of (portfolio - benchmark) daily differences, annualized
        active_return = port - bench
        tracking_error = active_return.std() * np.sqrt(periods)

        # Information ratio: active return / tracking error — skill per unit of active risk taken
        information_ratio = (active_return.mean() * periods) / tracking_error if tracking_error != 0 else np.nan

        # Cumulative returns for the window (for the performance chart)
        port_cum = (1 + port).prod() - 1
        bench_cum = (1 + bench).prod() - 1

        results.append({
            'date': date.strftime('%Y-%m-%d'),
            'beta': beta,
            'alpha': alpha,
            'tracking_error': tracking_error,
            'information_ratio': information_ratio,
            'portfolio_cum_return_window': port_cum,
            'benchmark_cum_return_window': bench_cum
        })

    comparison_df = pd.DataFrame(results)
    comparison_df.to_sql('mart_benchmark_comparison', conn, if_exists='replace', index=False)

    log_run('calc_benchmark_comparison', 'success', len(comparison_df))
    print(f"Calculated benchmark comparison for {len(comparison_df)} rolling windows.")
    print(comparison_df.tail())

except Exception as e:
    log_run('calc_benchmark_comparison', 'failed', 0, str(e))
    print(f"Error: {e}")

conn.close()
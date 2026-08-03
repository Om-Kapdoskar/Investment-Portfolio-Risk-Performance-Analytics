import subprocess
import sys
from datetime import datetime

steps = [
    ('Ingest market data', 'ingest.py'),
    ('Calculate returns', 'returns.py'),
    ('Load to database', 'load_to_db.py'),
    ('Calculate risk metrics', 'calc_risk_metrics.py'),
    ('Calculate benchmark comparison', 'calc_bench_comparison.py'),
    ('Calculate holding risk/return', 'calc_holding_risk_return.py'),
    ('Calculate factor exposure', 'calc_factor_exposure.py'),  # add this
]

print(f"=== Pipeline run started: {datetime.now().isoformat()} ===\n")

for step_name, script in steps:
    print(f"--- Running: {step_name} ({script}) ---")
    result = subprocess.run([sys.executable, script], capture_output=True, text=True)

    print(result.stdout)
    if result.returncode != 0:
        print(f"FAILED at step: {step_name}")
        print(result.stderr)
        print("\n=== Pipeline stopped due to failure ===")
        sys.exit(1)
    print(f"--- Completed: {step_name} ---\n")

print(f"=== Pipeline run completed successfully: {datetime.now().isoformat()} ===")


import sqlite3, pandas as pd
conn = sqlite3.connect('portfolio_analytics.db')
log = pd.read_sql("SELECT * FROM pipeline_log ORDER BY run_timestamp DESC LIMIT 10", conn)
print("\n--- Row counts per table ---")
for table in ['fact_prices', 'fact_daily_returns', 'mart_risk_metrics', 'mart_benchmark_comparison']:
    count = pd.read_sql(f"SELECT COUNT(*) as cnt FROM {table}", conn)
    print(f"{table}: {count['cnt'][0]} rows")

conn.close()